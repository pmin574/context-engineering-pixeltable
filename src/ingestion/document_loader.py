import os
import pixeltable as pxt
from pixeltable.iterators import DocumentSplitter
from typing import List


class DocumentIngestion:
    """
    Owns:
      - context_engineering.documents (pdf column)
      - context_engineering.document_chunks (view with chunked text)
      - embedding index on document_chunks.text named 'e5'

    IMPORTANT:
      - We only ever use ONE embedding index name: 'e5'
      - If you accidentally created multiple indices before, do a one-time reset:
          RESET_PIXELS=1 python ingest.py
        (or run the reset command I give below)
    """

    def __init__(self, dir_name: str = "context_engineering"):
        self.dir_name = dir_name
        self.chunk_size = int(os.getenv("CHUNK_SIZE", "300"))
        self.setup_tables()

    def setup_tables(self):
        # Optional one-time reset (wipes this Pixeltable directory)
        if os.getenv("RESET_PIXELS", "").strip() == "1":
            try:
                pxt.drop_dir(self.dir_name, force=True)
                print(f"🧹 Dropped Pixeltable dir '{self.dir_name}' (RESET_PIXELS=1)")
            except Exception as e:
                print(f"⚠️ Could not drop dir '{self.dir_name}': {e}")

        # Make dir if needed
        try:
            pxt.create_dir(self.dir_name, if_exists="ignore")
        except TypeError:
            # Some versions may not have if_exists; fallback
            try:
                pxt.create_dir(self.dir_name)
            except Exception:
                pass

        # Create (or reuse) documents table
        self.documents_t = pxt.create_table(
            f"{self.dir_name}.documents",
            {"pdf": pxt.Document},
            if_exists="ignore",
        )

        # Create (or reuse) chunks view
        # If your Pixeltable supports if_exists for create_view, use ignore.
        # If not, we'll try to get the existing view.
        try:
            self.documents_chunks = pxt.create_view(
                f"{self.dir_name}.document_chunks",
                self.documents_t,
                iterator=DocumentSplitter.create(
                    document=self.documents_t.pdf,
                    separators="token_limit",
                    limit=self.chunk_size,
                ),
                if_exists="ignore",
            )
        except TypeError:
            # Older signature: no if_exists on create_view
            try:
                self.documents_chunks = pxt.get_table(f"{self.dir_name}.document_chunks")
            except Exception:
                self.documents_chunks = pxt.create_view(
                    f"{self.dir_name}.document_chunks",
                    self.documents_t,
                    iterator=DocumentSplitter.create(
                        document=self.documents_t.pdf,
                        separators="token_limit",
                        limit=self.chunk_size,
                    ),
                )

        print("✅ Document tables ready")

    def add_embedding_index(self):
        """
        Create one embedding index named 'e5' and never create others.
        """
        from pixeltable.functions.huggingface import sentence_transformer

        embed_model_id = os.getenv("EMBEDDING_MODEL", "intfloat/e5-large-v2")
        embed_model = sentence_transformer.using(model_id=embed_model_id)

        # Add exactly one named index. If it exists, do nothing.
        try:
            self.documents_chunks.add_embedding_index(
                column="text",
                string_embed=embed_model,
                idx_name="e5",
                if_exists="ignore",
            )
            print(f"✅ Added embedding index 'e5' using {embed_model_id}")
            return
        except TypeError:
            # Some versions might use different param names.
            pass
        except Exception as e:
            # If it already exists, Pixeltable may throw; we treat as OK.
            msg = str(e).lower()
            if "already exists" in msg or "exists" in msg:
                print("ℹ️ Embedding index 'e5' already exists; continuing.")
                return
            raise

        # Fallback: older signature without if_exists/idx_name
        try:
            self.documents_chunks.add_embedding_index(column="text", string_embed=embed_model)
            print(f"✅ Added embedding index (unnamed) using {embed_model_id}")
        except Exception as e:
            msg = str(e).lower()
            if "already exists" in msg or "exists" in msg:
                print("ℹ️ Embedding index already exists; continuing.")
                return
            raise

    def ingest_documents(self, file_paths: List[str]):
        # Insert PDFs as Document objects
        self.documents_t.insert({"pdf": path} for path in file_paths)
        print(f"✅ Ingested {len(file_paths)} documents")

