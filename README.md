# Mediterranean Outdoor Design Search and Recommendation Engine
**A Computer Vision Approach to Finding Inspiration**

**Author:** Leah Tonetti  

## Product Overview
Landscape and patio design are inherently visual. Users know what they want when they see it, but lack the vocabulary to search for it, leading to high bounce rates and abandoned discovery funnels.
This project is a fully functional, stateful web app that solves this visual friction problem. It leverages deep learning and multimodal AI to allow users to search a curated Outdoor Mediterranean Design Catalog using natural language, image uploads, and isolated design elements.

## Machine Learning Architecture
This application bypasses traditional metadata tagging by using a suite of modern machine learning models to analyze raw pixels and semantic meaning.
* Multimodal Vector Search (CLIP + FAISS): Projects both images and text into a shared 512-dimensional latent space. FAISS enables millisecond retrieval of exact visual matches and allows for Latent Space Math  to steer recommendations.
* Zero-Shot Object Detection (OWL-ViT): Automatically isolates and bounds specific design elements (planters, seating, stonework) within a user's uploaded photo without requiring a custom-trained object detection model.
* Stateful Recommendation Engine: Solves the "cold start" problem by dynamically logging user session interactions. It calculates the mathematical centroid of clicked images to build a real-time, personalized home feed.
* Unsupervised Feature Exctraction (K-Means): Runs parallel to the neural network pipeline to automatically cluster and extract dominant hex color palettes from raw RGB pixel arrays

## Repository Structure
* `/data/raw/`: Contains images acquired from Unsplash API and duplicates removed (550 total)
* `/data/mediterranean_index.faiss/`: Compiled FAISS database
* `/data/image_mapping.pkl/`: Serialized file path mappings
* `/notebooks/`: Contains the pipeline for data acquisition, cleaning, and machine learning
* `/notebooks/01_data_acquisition.ipynb`: Unsplash API ingestion
* `/notebooks/02_data_cleaning.ipynb`: Cryptographic Hashing image deduplication
* `/notebooks/03_feature_extraction.ipynb`: CLIP embeddings & FAISS indexing
* `/notebooks/04_test_ml_logic.ipynb`: Prototype retrieval, vector arithmetic, K-Means clustering
* 'app.py': Production Streamlit App
* 'requirements.txt': Environment dependencies
* 'README.md'


## Prerequisites, Installation & Execution
To run this project, ensure you have Python 3.8+ installed. 

1. Clone the repo and navigate into the project directory
2. Recommended to use a virtual environment to avoid dependency conflicts
3. Install the required dependencies using:
   `pip install -r requirements.txt`
4. Launch the production Streamlit app locally using:
   `streamlit run app.py`
5. The app will automatically open in your default web browser at http:localhost:8501

## Rebuilding the Data Pipeline
The repo is pre-loaded with the compiled mediterranean_index.faiss database but if you wish to add your own images to the data/raw/ folder, you can rebuild the vector database by running the Jupyter Notebooks in sequential order:
1. Open your Jupyter environment.
2. Run `/notebooks/03_feature_extraction.ipynb` to process the new images and overwrite the FAISS index.
