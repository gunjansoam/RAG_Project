
import os

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from model2vec import StaticModel
from pypdf import PdfReader
from pypdf.errors import PyPdfError

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

api_key = os.getenv("ANTHROPIC_API_KEY")
model_name = os.getenv("CLAUDE_MODEL")

if not api_key or not model_name:
    raise ValueError("Missing Claude API configuration")


class StaticEmbeddings(Embeddings):
    """Small embedding model (about 30 MB) that runs without PyTorch.

    This keeps the app inside the 512 MB of RAM on Render's free plan.
    """

    def __init__(self, model_name):
        self.model = StaticModel.from_pretrained(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


# Load embedding model once
embeddings = StaticEmbeddings("minishlab/potion-base-8M")

# Load Claude once
llm = ChatAnthropic(
    model=model_name,
    anthropic_api_key=api_key
)

# Store the current document vector database (in memory, one PDF at a time)
vectorstore = None

prompt = ChatPromptTemplate.from_template("""
You are a helpful PDF question-answering assistant.

Answer using only the provided document context.

If the answer is not available, say:
"The answer is not available in this PDF."

Context:
{context}

Question:
{question}

Answer:
""")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_pdf():
    global vectorstore

    if "pdf" not in request.files:
        return jsonify({"error": "Please select a PDF file"}), 400

    file = request.files["pdf"]

    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are allowed"}), 400

    try:
        documents = [
            Document(
                page_content=page.extract_text() or "",
                metadata={"page": number}
            )
            for number, page in enumerate(PdfReader(file.stream).pages)
        ]

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            return jsonify({
                "error": "No readable text found. "
                         "Scanned or image-only PDFs are not supported."
            }), 400

        vectorstore = InMemoryVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        return jsonify({
            "message": "PDF uploaded successfully!",
            "pages": len(documents),
            "chunks": len(chunks)
        })

    except PyPdfError:
        return jsonify({
            "error": "This PDF could not be read. "
                     "It may be damaged or password-protected."
        }), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask_question():

    if vectorstore is None:
        return jsonify({
            "error": "Please upload a PDF first"
        }), 400

    question = request.json.get("question", "").strip()

    if not question:
        return jsonify({"error": "Enter a question"}), 400

    try:
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 3}
        )

        retrieved_docs = retriever.invoke(question)

        context = "\n\n".join(
            doc.page_content for doc in retrieved_docs
        )

        formatted_prompt = prompt.invoke({
            "context": context,
            "question": question
        })

        response = llm.invoke(formatted_prompt)

        answer = response.content

        if isinstance(answer, list):
            answer = "\n".join(
                block.get("text", "")
                for block in answer
                if isinstance(block, dict) and block.get("type") == "text"
            )

        sources = [
            {
                "page": doc.metadata.get("page", 0) + 1,
                "source": "Uploaded PDF"
            }
            for doc in retrieved_docs
        ]

        return jsonify({
            "answer": answer,
            "sources": sources
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({"error": "PDF is too large. The limit is 10 MB."}), 413


@app.route("/health")
def health():
    return jsonify({"status": "running"})


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
