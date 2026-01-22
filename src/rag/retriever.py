import pixeltable as pxt


def _resultset_to_dicts(rs):
    """
    Pixeltable .collect() returns a ResultSet (not a pandas DataFrame).
    Convert it to a list[dict] in a version-tolerant way.
    """
    if rs is None:
        return []

    # Newer Pixeltable versions may have conversion helpers
    for method_name in ("to_dicts", "dicts", "as_dicts"):
        if hasattr(rs, method_name):
            try:
                out = getattr(rs, method_name)()
                if isinstance(out, list):
                    return out
            except Exception:
                pass

    # Sometimes there's a pandas helper
    if hasattr(rs, "to_pandas"):
        try:
            df = rs.to_pandas()
            return df.to_dict(orient="records")
        except Exception:
            pass

    # Fallback: try iterating rows directly
    try:
        return [dict(row) for row in rs]
    except Exception:
        pass

    # Last resort: try row access by index
    try:
        n = len(rs)
        out = []
        for i in range(n):
            out.append(dict(rs[i]))
        return out
    except Exception:
        return []


def _similarity_with_best_index(colref, query: str):
    """
    Pixeltable changes the keyword for choosing an embedding index across versions.
    Also, if multiple indices exist, Pixeltable asks you to specify which one.

    We try a few possible kwarg names in order:
      idx_name, index_name, idx
    If none work, fall back to the plain call.
    """
    # Try the index selection kwargs Pixeltable has used across versions
    for kw in ("idx_name", "index_name", "idx"):
        try:
            return colref.similarity(query, **{kw: "e5"})
        except TypeError:
            continue
        except Exception:
            # if something else goes wrong, keep trying other kwargs
            continue

    # Fall back: maybe only one index exists
    return colref.similarity(query)


def find_documents(query: str, top_k: int = 5, idx_name: str = "e5"):
    """
    RAG function - retrieves relevant document chunks.
    Returns: list[{text: str, similarity: float}]
    """
    try:
        documents_chunks = pxt.get_table("context_engineering.document_chunks")

        # Pick the best available embedding index (or fall back)
        sim = _similarity_with_best_index(documents_chunks.text, query)

        q = (
            documents_chunks
            .order_by(sim, asc=False)
            .select(documents_chunks.text, similarity=sim)
            .limit(int(top_k))
        )

        rs = q.collect()
        rows = _resultset_to_dicts(rs)

        out = []
        for r in rows:
            # Keys can vary depending on Pixeltable version;
            # we normalize them.
            text_val = r.get("text") if isinstance(r, dict) else None
            sim_val = r.get("similarity") if isinstance(r, dict) else None

            if text_val is None and isinstance(r, dict):
                # sometimes it comes back as fully-qualified column name
                for k in r.keys():
                    if k.endswith(".text"):
                        text_val = r[k]
                        break

            if sim_val is None and isinstance(r, dict):
                for k in r.keys():
                    if "similarity" in k:
                        sim_val = r[k]
                        break

            if text_val is None:
                continue

            out.append({
                "text": str(text_val),
                "similarity": float(sim_val) if sim_val is not None else 0.0
            })

        return out

    except Exception as e:
        print(f"⚠️  RAG search failed: {e}")
        return []

