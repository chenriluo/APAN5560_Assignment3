from typing import Union
from fastapi import FastAPI
from pydantic import BaseModel
from app.bigram_model import BigramModel
from PIL import Image
from fastapi import File, UploadFile
from fastapi.responses import Response
from app.cnn_model import predict_image
from app.gan_model import sample_png_base64, sample_png_bytes

app = FastAPI()

corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. \
    It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective",
]

bigram_model = BigramModel(corpus)

class TextGenerationRequest(BaseModel):
    start_word: str
    length: int

@app.get("/")
def read_root():
    return {"Hello": "World", "services": ["bigram", "cnn", "gan"]}

@app.post("/generate")
def generate_text(req: TextGenerationRequest):
    text = bigram_model.generate_text(req.start_word, req.length)
    return {"generated_text": text}

# ---------------- CNN Section ----------------
@app.post("/cnn/predict")
async def predict_cnn(file: UploadFile = File(...)):
    """
    Upload an image and get CIFAR-10 class prediction.
    """
    image_bytes = await file.read()
    prediction = predict_image(image_bytes)
    return {"predicted_class": prediction}

# ---------------- GAN Section ----------------
@app.get("/gan/generate")
def gan_generate(num: int = 32, nrow: int = 8):
    b64 = sample_png_base64(num=num, nrow=nrow)
    return {"image_base64": b64}

@app.get("/gan/generate_png")
def gan_generate_png(num: int = 32, nrow: int = 8):
    png_bytes = sample_png_bytes(num=num, nrow=nrow)
    return Response(content=png_bytes, media_type="image/png")
