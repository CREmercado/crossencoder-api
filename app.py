import os
from typing import List
from fastapi import FastAPI, Header
from pydantic import BaseModel
import torch
from sentence_transformers import CrossEncoder

# === Initialization and Setup Block ===

# 1) Device Selection
#    - Check if a CUDA-enabled GPU is available via PyTorch.
#    - If available, use "cuda" for GPU computations; otherwise, fall back to "cpu".
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2) Model Identification
#    - Retrieve the model ID from environment variables using "MODEL_ID".
#    - If not set, default to "cross-encoder/ms-marco-MiniLM-L6-v2".
model_id = os.getenv("MODEL_ID", "cross-encoder/ms-marco-MiniLM-L6-v2")

# 3) Model Loading
#    - Initialize a CrossEncoder model with the specified model_id and computation device.
#    - This model will be used later for predicting scores for input pairs.
model = CrossEncoder(model_id, device=device)

# 4) FastAPI App Initialization
#    - Create a FastAPI application instance.
#    - This instance will be used to define API routes and serve HTTP requests.
app = FastAPI()

class RerankInput(BaseModel):
    """
    Pydantic model representing the input structure for reranking.

    Attributes
    ----------
    pairs : List[List[str]]
        A list of item pairs, where each pair is a list of strings. 
        These pairs will be used as input for the reranking model.
    """

    # === Data Structure Definition Block ===
    # 1) Define 'pairs' as a list of lists of strings.
    #    - Each inner list represents a single pair of items to be evaluated.
    #    - Ensures type validation and data integrity using Pydantic's BaseModel features.
    pairs: List[List[str]]

@app.get("/health")
def health():
    """
    Health check function that provides system and model status.

    Returns
    -------
    dict
        Dictionary containing the status of the system, the active device, 
        and the identifier of the model currently in use.
    """

    # === Health Status Response Block ===
    # 1) Return a dictionary that includes:
    #    - "status": static value "ok" to indicate service is running.
    #    - "device": current device being used for computations (e.g., CPU or GPU).
    #    - "model": identifier string for the loaded model.
    return {"status": "ok", "device": device, "model": model_id}

@app.post("/rerank")
def rerank(data: RerankInput, authorization: str | None = Header(default=None)):
    """
    Rerank function that predicts scores for a set of input pairs.

    Parameters
    ----------
    data : RerankInput
        Input object containing pairs of items to be reranked.
    authorization : str | None, optional
        Authorization header for request validation (default is None).

    Returns
    -------
    dict
        Dictionary containing the computed scores in list format.
    """

    # === Score Prediction Block ===
    # 1) Call the model's prediction method using the provided pairs from the input.
    # 2) Convert the model's output (likely a NumPy array or tensor) to a Python list.
    scores = model.predict(data.pairs)

    # === Response Construction Block ===
    # 3) Return the scores inside a dictionary under the key "scores".
    return {"scores": scores.tolist()}
