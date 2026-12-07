from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
import shutil
import uuid
import cv2
import httpx
import os
from dotenv import load_dotenv
import numpy as np
from pymongo import MongoClient
from pymongo.errors import PyMongoError

app = FastAPI(
    title="Smart Inventory AI Service",
    version="1.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
# MongoDB connection
load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")

if not MONGODB_URI:
    raise RuntimeError("MONGODB_URI is missing from .env file")

client = MongoClient(
    MONGODB_URI,
    serverSelectionTimeoutMS=10000
)

db = client["smart_inventory"]

product_images_collection = db["product_images"]
category_examples_collection = db["category_examples"]

product_images_collection = db["product_images"]
# Store customer-confirmed category examples
category_examples_collection = db["category_examples"]

IMAGE_FOLDER = Path("reference_images")
IMAGE_FOLDER.mkdir(exist_ok=True)


@app.get("/")
def home():
    return {"message": "Smart Inventory AI Service is running!"}



@app.post("/upload-image")
async def upload_image(
    product_id: str,
    file: UploadFile = File(...)
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid image")

    extension = Path(file.filename or "").suffix.lower()

    if extension not in [".jpg", ".jpeg", ".png", ".webp"]:
        raise HTTPException(status_code=400, detail="Unsupported image format")

    image_id = str(uuid.uuid4())
    image_name = image_id + extension
    image_path = IMAGE_FOLDER / image_name

    try:
        # Save image locally
        with image_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Save image metadata in MongoDB
        image_document = {
            "image_id": image_id,
            "product_id": product_id,
            "filename": image_name,
            "original_filename": file.filename,
            "image_path": str(image_path)
        }

        product_images_collection.insert_one(image_document)

        return {
            "message": "Product reference image saved successfully",
            "image_id": image_id,
            "product_id": product_id,
            "filename": image_name
        }

    except Exception as e:
        image_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/db-test")
def test_database():
    try:
        client.admin.command("ping")

        return {
            "message": "MongoDB connected successfully!",
            "database": db.name,
            "collection": product_images_collection.name
        }

    except PyMongoError as e:
        raise HTTPException(
            status_code=500,
            detail=f"MongoDB connection failed: {str(e)}"
        )
        



@app.post("/recognize-image")
async def recognize_image(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid image")

    image_bytes = await file.read()

    query_array = np.frombuffer(image_bytes, np.uint8)
    query_image = cv2.imdecode(query_array, cv2.IMREAD_COLOR)

    if query_image is None:
        raise HTTPException(status_code=400, detail="Unable to read image")

    orb = cv2.ORB_create(nfeatures=1000)

    query_keypoints, query_descriptors = orb.detectAndCompute(
        query_image, None
    )

    if query_descriptors is None or len(query_descriptors) < 2:
        return {
            "message": "Not enough recognizable features",
            "suggested_category": None,
            "confidence": 0,
            "matches": []
        }

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    examples = category_examples_collection.find(
        {"descriptors": {"$exists": True}}
    )

    category_scores = {}

    for example in examples:

        stored_descriptors = np.array(
            example["descriptors"], dtype=np.uint8
        )

        if len(stored_descriptors) < 2:
            continue

        matches = matcher.knnMatch(
            query_descriptors,
            stored_descriptors,
            k=2
        )

        good_matches = []

        for pair in matches:
            if len(pair) == 2:
                m, n = pair

                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        category = example["category"]
        score = len(good_matches)

        category_scores[category] = (
            category_scores.get(category, 0) + score
        )

    if not category_scores or max(category_scores.values()) == 0:
        return {
            "message": "No similar category found",
            "suggested_category": None,
            "confidence": 0,
            "matches": []
        }

    ranked_categories = sorted(
        category_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_category, best_score = ranked_categories[0]

    total_score = sum(category_scores.values())

    confidence = round(
        (best_score / total_score) * 100, 2
    )

    results = [
        {
            "category": category,
            "matching_features": score
        }
        for category, score in ranked_categories
    ]

    return {
        "message": "Category recognition completed",
        "suggested_category": best_category,
        "confidence": confidence,
        "matches": results
    }

            

@app.post("/learn-category")
async def learn_category(
    category: str,
    file: UploadFile = File(...)
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    # Normalize category sent by Flutter
    category = category.strip().lower()

    allowed_categories = [
        "switch",
        "socket",
        "mcb",
        "wire",
        "bulb",
        "fan",
        "plug"
    ]

    if category not in allowed_categories:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category: {category}"
        )

    image_bytes = await file.read()

    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Unable to read image"
        )

    # Extract ORB image features
    orb = cv2.ORB_create(nfeatures=1000)

    keypoints, descriptors = orb.detectAndCompute(
        image, None
    )

    if descriptors is None:
        raise HTTPException(
            status_code=400,
            detail="No recognizable image features found"
        )

    image_id = str(uuid.uuid4())
    image_name = image_id + ".jpg"
    image_path = IMAGE_FOLDER / image_name

    try:
        success = cv2.imwrite(
            str(image_path), image
        )

        if not success:
            raise Exception("Unable to save image")

        category_examples_collection.insert_one({
            "image_id": image_id,
            "category": category,
            "image_path": str(image_path),
            "descriptors": descriptors.tolist(),
            "feature_count": len(keypoints)
        })

        return {
            "message": "Category learned successfully",
            "image_id": image_id,
            "category": category,
            "feature_count": len(keypoints)
        }

    except Exception as e:
        image_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
