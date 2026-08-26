import os

CHUNK_SIZE_WORDS = int(os.getenv("CHUNK_SIZE_WORDS", "180"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "40"))

ANSWER_TOP_K = int(os.getenv("ANSWER_TOP_K", "5"))

# Minimum cosine similarity the best retrieved chunk must clear before we
# even attempt an answer. Two defaults because the two embedders produce
# scores on different scales (dense semantic vs. sparse hashed term freq).
MIN_SIMILARITY_SEMANTIC = float(os.getenv("ANSWER_MIN_SIMILARITY_ST", "0.15"))
MIN_SIMILARITY_HASHED = float(os.getenv("ANSWER_MIN_SIMILARITY_HASH", "0.12"))

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
