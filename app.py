
import os
import tempfile
import uuid

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

api_key = os.getenv("ANTHROPIC_API_KEY")
model_name = os.getenv("CLAUDE_MODEL")

if not api_key or not model_name:
    raise ValueError("Missing Claude API configuration")

# Load embedding model once
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load Claude once
llm = ChatAnthropic(
    model=model_name,
    anthropic_api_key=api_key
)

# Store the current document vector database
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

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False
        ) as temp:
            file.save(temp.name)
            temp_path = temp.name

        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        if not documents:
            return jsonify({"error": "PDF contains no readable pages"}), 400

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_documents(documents)

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name="pdf_" + uuid.uuid4().hex
        )

        return jsonify({
            "message": "PDF uploaded successfully!",
            "pages": len(documents),
            "chunks": len(chunks)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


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
                if isinstance(block, dict)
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


@app.route("/health")
def health():
    return jsonify({"status": "running"})


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
