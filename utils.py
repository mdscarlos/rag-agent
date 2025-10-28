import hashlib

from typing import Tuple, List
from pydantic import BaseModel

from streamlit.runtime.uploaded_file_manager import UploadedFile

from io import BytesIO
from docling_core.types.io import DocumentStream

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from langchain_docling.picture_description import PictureDescriptionLangChainOptions

from langchain.text_splitter import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP
from config import llm_model_name, logger

from llm import llm

from neo4j_client import graph, vectorstore

from tools import extract_knowledge_graph

class ImageNode(BaseModel):
    id: str
    uri: str
    page: int
    annotation: str


def handle_upload(file: UploadedFile) -> None:
    logger.debug(file)
    doc_id = hashlib.md5(file.name.encode()).hexdigest()[:16] # 16 characters is enough for a unique document ID
    logger.debug(file.type)
    match file.type:
        case "application/pdf":
            chunks, ids = ingest_pdf(file, doc_id)
            extract_knowledge_graph(llm, graph, chunks, ids, doc_id=doc_id)
        case _:
            raise ValueError(f"Unsupported file type: {file.type}. Only PDF files are supported.")

def ingest_pdf(file: UploadedFile, doc_id: str) -> Tuple[List[str], List[str]]:
    pipeline_options = PdfPipelineOptions(allow_external_plugins=True)
    pipeline_options.do_picture_description = True
    pipeline_options.picture_description_options = PictureDescriptionLangChainOptions(
        llm=llm,
        prompt=("Transcribe the document ensuring that the transcription is in the same language as the original text. Be consise and accurate. In addition to the transcription, describe the image in 1-2 paragraphs. Reply strictly with this format and nothing else: `<!-- image -->\n!Transcription: {transcription}\n!Description: {description}`"),
        provenance=llm_model_name,
        picture_area_threshold=0.001,
    )
    pipeline_options.images_scale = 2.0
    pipeline_options.generate_picture_images = True
    pipeline_options.generate_page_images = True

    doc_converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )
    
    conv_res = doc_converter.convert(DocumentStream(name=file.name, stream=BytesIO(file.getvalue())))
    doc = conv_res.document
    
    pdf_text = doc.export_to_markdown(image_placeholder="<!-- image --/>")

    image_nodes = []
    for pic in doc.pictures:
        image_id = f"{doc_id}_image_{pic.self_ref.split('/')[-1]}"
        uri = f"s3://{image_id}" #TBD: implement s3 upload
        page = pic.prov[0].page_no or 0
        annotation = pic.annotations[0].text if pic.annotations and hasattr(pic.annotations[0], "text") else None
        image_nodes.append(ImageNode(
            id=image_id,
            uri=uri,
            page=page,
            annotation=annotation
        ))

    chunks, ids = save_document_text(file.name, doc_id, pdf_text)
    save_document_images(doc_id, image_nodes)
    
    return chunks, ids

def save_document_text(file_name: str, doc_id: str, text: str) -> Tuple[List[str], List[str]]:
    chunks = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, length_function=len).split_text(text=text)
    metadatas = [{"doc_id": doc_id} for _ in range(len(chunks))] # Ensure metadata list matches number of chunks
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))] # Provide stable, unique ids to chunks
    vectorstore.add_texts(chunks, metadatas, ids) # Add chunks to vectorstore
    graph.query(
        """
        MERGE (d:Document {id: $doc_id})
        ON CREATE SET d.name = $file_name, d.mimeType = 'application/pdf', d.createdAt = datetime()
        WITH d
        UNWIND $rows AS row
        MERGE (c:Chunk {id: row.id})
        MERGE (d)-[:HAS_CHUNK]->(c)
        """,
        params={"doc_id": doc_id, "file_name": file_name, "rows": [{"id": i} for i in ids]},
    )
    return chunks, ids

def save_document_images(doc_id: str, images: List[ImageNode]) -> None:
    if images:
        graph.query(
            """
                MERGE (d:Document {id: $doc_id})
                WITH d
                UNWIND $rows AS row
                MERGE (i:Image {id: row.id})
                SET i.uri = row.uri, i.page = row.page, i.annotation = row.annotation
                MERGE (d)-[:HAS_IMAGE]->(i)
            """,
            params={"doc_id": doc_id, "rows": [image.model_dump() for image in images]},
        )

#TBD: implement ingest_image with Docling VLM pipeline
# def ingest_image():
    # pipeline_options = VlmPipelineOptions(
    #     enable_remote_services=True,
    #     allow_external_plugins=True,
    # )
    # pipeline_options.vlm_options = ApiVlmOptions(
    #     url=f"{llm_base_url}/v1/chat/completions",
    #     params={"model": llm_model_name},
    #     headers=({"Authorization": f"Bearer {llm_api_key}"} if llm_api_key else {}),
    #     prompt="Transcribe the image ensuring that the transcription is in the same language as the original text. Be consise and accurate. If no text is detected, describe what you see in 1-3 paragraphs.",
    #     timeout=300,
    #     scale=2.0,
    #     response_format=ResponseFormat.DOCTAGS,
    # )