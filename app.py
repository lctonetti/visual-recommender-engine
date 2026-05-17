import os
import random
import torch
import faiss
import pickle
import numpy as np
from sklearn.cluster import KMeans
import streamlit as st
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, OwlViTProcessor, OwlViTForObjectDetection

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Visual Recommender", layout="wide")
st.title("Mediterranean Design Search")
st.markdown("Search by text, upload an image, or click any photo to isolate specific design elements.")

# --- 2. DYNAMIC ROUTING ---
PROJECT_ROOT = os.getcwd()
DB_DIR = os.path.join(PROJECT_ROOT, "data")

# --- 3. CACHE THE SYSTEM ---
@st.cache_resource
def load_system():
    # Load Core Search Engine (CLIP)
    model_id = "openai/clip-vit-base-patch32"
    clip_model = CLIPModel.from_pretrained(model_id)
    clip_processor = CLIPProcessor.from_pretrained(model_id)
    
    # Load Object Detector (OWL-ViT)
    owl_processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
    owl_model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
    
    # Load Database
    index = faiss.read_index(os.path.join(DB_DIR, "mediterranean_index.faiss"))
    with open(os.path.join(DB_DIR, "image_mapping.pkl"), "rb") as f:
        image_paths = pickle.load(f)
        
    return clip_model, clip_processor, owl_model, owl_processor, index, image_paths

clip_model, clip_processor, owl_model, owl_processor, index, image_paths = load_system()

# --- 4. SESSION STATE MANAGEMENT ---
if "active_seed" not in st.session_state:
    st.session_state.active_seed = None
if "taste_profile" not in st.session_state:
    st.session_state.taste_profile = [] # The empty list to store history

# Helper function to grab the vector of an image
def get_single_image_vector(image_input):
    if hasattr(image_input, 'seek'):
        image_input.seek(0)
    image = Image.open(image_input).convert("RGB") if isinstance(image_input, (str, os.PathLike)) or hasattr(image_input, 'read') else image_input
    inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        output = clip_model.get_image_features(**inputs)
    tensor = output.pooler_output if hasattr(output, 'pooler_output') else (output.image_embeds if hasattr(output, 'image_embeds') else output)
    embedding = tensor.cpu().numpy()
    return embedding / np.linalg.norm(embedding)

def set_seed(new_seed):
    st.session_state.active_seed = new_seed
    if new_seed is not None:
        vec = get_single_image_vector(new_seed)
        st.session_state.taste_profile.append(vec)

def clear_all():
    st.session_state.active_seed = None
    st.session_state.query_input = ""
    # We do NOT clear the taste profile here! We want the app to remember even after they hit Reset.
    
def nuke_history():
    # A true hard reset for when they want to start over completely
    st.session_state.active_seed = None
    st.session_state.query_input = ""
    st.session_state.taste_profile = []

# --- 5. COGNITIVE RETRIEVAL FUNCTIONS ---
# Text matches
def get_text_matches(text_query, top_k=12):
    inputs = clip_processor(text=[text_query], return_tensors="pt", padding=True)
    with torch.no_grad():
        output = clip_model.get_text_features(**inputs)
    tensor = output.pooler_output if hasattr(output, 'pooler_output') else (output.text_embeds if hasattr(output, 'text_embeds') else output)
    embedding = tensor.cpu().numpy()
    embedding = embedding / np.linalg.norm(embedding)
    distances, indices = index.search(embedding.astype('float32'), top_k)
    return distances[0], indices[0]

# Visually similar matches
def get_image_matches(seed_image, top_k=12):
    if hasattr(seed_image, 'seek'):
        seed_image.seek(0)
    image = Image.open(seed_image).convert("RGB") if isinstance(seed_image, (str, os.PathLike)) or hasattr(seed_image, 'read') else seed_image
    inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        output = clip_model.get_image_features(**inputs)
    tensor = output.pooler_output if hasattr(output, 'pooler_output') else (output.image_embeds if hasattr(output, 'image_embeds') else output)
    embedding = tensor.cpu().numpy()
    embedding = embedding / np.linalg.norm(embedding)
    distances, indices = index.search(embedding.astype('float32'), top_k + 1)
    return distances[0], indices[0]

# Multimodal matches (text + visual)
def get_multimodal_matches(text_query, seed_image, text_weight=0.5, top_k=12):
    """Combines text and image vectors for composite mathematical search."""
    # Process the Image Vector
    if hasattr(seed_image, 'seek'):
        seed_image.seek(0)
    image = Image.open(seed_image).convert("RGB") if isinstance(seed_image, (str, os.PathLike)) or hasattr(seed_image, 'read') else seed_image
    img_inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        img_output = clip_model.get_image_features(**img_inputs)
    img_tensor = img_output.pooler_output if hasattr(img_output, 'pooler_output') else (img_output.image_embeds if hasattr(img_output, 'image_embeds') else img_output)
    img_embedding = img_tensor.cpu().numpy()
    
    # Process the Text Vector
    txt_inputs = clip_processor(text=[text_query], return_tensors="pt", padding=True)
    with torch.no_grad():
        txt_output = clip_model.get_text_features(**txt_inputs)
    txt_tensor = txt_output.pooler_output if hasattr(txt_output, 'pooler_output') else (txt_output.text_embeds if hasattr(txt_output, 'text_embeds') else txt_output)
    txt_embedding = txt_tensor.cpu().numpy()
    
    # Vector Arithmetic (Weighted Addition)
    img_weight = 1.0 - text_weight
    combined_embedding = (txt_embedding * text_weight) + (img_embedding * img_weight)
    
    # Normalize and Search
    combined_embedding = combined_embedding / np.linalg.norm(combined_embedding)
    distances, indices = index.search(combined_embedding.astype('float32'), top_k)
    return distances[0], indices[0]

# K-Means Color Extractor
@st.cache_data
def extract_dominant_colors(image_input, k=5):
    """Uses unsupervised ML to cluster pixels into a dominant hex palette."""
    # Load the raw human-readable image
    image = Image.open(image_input).convert("RGB") if isinstance(image_input, (str, os.PathLike)) or hasattr(image_input, 'read') else image_input
    
    # Shrink the image so the math is quick
    image = image.resize((100, 100))
    
    # Flatten the image into a 2D array of RGB pixels
    pixels = np.array(image).reshape(-1, 3)
    
    # Run the K-Means clustering algorithm
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(pixels)
    
    # Grab cetnroids and convert them to web-safe Hex codes
    colors = kmeans.cluster_centers_
    hex_colors = ['#{:02x}{:02x}{:02x}'.format(int(c[0]), int(c[1]), int(c[2])) for c in colors]
    
    return hex_colors

# --- 6. OBJECT DETECTION (OWL-ViT) ---
def extract_design_elements(image_input):
    image = Image.open(image_input).convert("RGB") if isinstance(image_input, (str, os.PathLike)) or hasattr(image_input, 'read') else image_input
    
    queries = [
        "planter pot vase urn",                             # Catches all greenery containers
        "chair bench sofa seating stool",                   # Catches all places to sit
        "table desk dining coffee table",                   # Catches all surface furniture
        "fountain pool water feature birdbath",             # Catches all water elements
        "lantern sconce chandelier outdoor lighting",       # Catches all light fixtures
        "stone patio floor pavement tile",                  # Catches hardscaping
        "wrought iron gate fence railing door"              # Catches metalwork
    ]
    
    # 2. The Clean UI Translation (What the User reads)
    label_mapping = {
        "planter pot vase urn": "Planter & Pottery",
        "chair bench sofa seating stool": "Seating",
        "table desk dining coffee table": "Tables & Surfaces",
        "fountain pool water feature birdbath": "Water Feature",
        "lantern sconce chandelier outdoor lighting": "Lighting",
        "stone patio floor pavement tile": "Stone & Tile",
        "wrought iron gate fence railing door": "Ironwork"
    }
    
    inputs = owl_processor(text=[queries], images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = owl_model(**inputs)
        
    target_sizes = torch.Tensor([image.size[::-1]])
    
    # Bypass wrapper bug
    if hasattr(owl_processor, "image_processor"):
        core_processor = owl_processor.image_processor
    elif hasattr(owl_processor, "feature_extractor"):
        core_processor = owl_processor.feature_extractor
    else:
        core_processor = owl_processor
        
    results = core_processor.post_process_object_detection(outputs=outputs, target_sizes=target_sizes)
        
    boxes, scores, labels = results[0]["boxes"], results[0]["scores"], results[0]["labels"]
    
    crops = []
    for box, score, label in zip(boxes, scores, labels):
        if score.item() > 0.12: 
            box = [int(i) for i in box.tolist()]
            cropped_img = image.crop((box[0], box[1], box[2], box[3]))
            crops.append((queries[label.item()].title(), cropped_img))
    return crops

# --- 7. FRONTEND UI & LOGIC ---
col_search, col_upload = st.columns([3, 1])
with col_search:
    # Context-aware search bar that physically changes based on state
    if st.session_state.active_seed is None:
        query = st.text_input("What are you looking for?", placeholder="e.g., quiet garden courtyard", key="query_input")
    else:
        query = st.text_input("✨ Modifier (Adding concept to the image below):", placeholder="e.g., 'blue', 'string lights'", key="query_input")

with col_upload:
    uploaded_file = st.file_uploader("Or upload inspiration", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and st.session_state.active_seed != uploaded_file:
    set_seed(uploaded_file)

if query and st.session_state.active_seed is None:
    st.markdown(f"### Results for: *{query}*")
    distances, indices = get_text_matches(query)
    
elif st.session_state.active_seed is not None:
    # --- DETAIL VIEW MODE ---
    col_main, col_details = st.columns([2, 3])
    
    with col_main:
        st.markdown("### 📷 Active Inspiration")
        if isinstance(st.session_state.active_seed, Image.Image):
            st.image(st.session_state.active_seed, use_container_width=True, caption="Isolated Element")
        else:
            st.image(Image.open(st.session_state.active_seed), use_container_width=True, caption="Pristine Space")

        # The K-Means Color Palette
        st.markdown("##### 🎨 Dominant Palette")
        palette = extract_dominant_colors(st.session_state.active_seed)
        
        # Draw 5 color swatches
        color_cols = st.columns(5)
        for i, color in enumerate(palette):
            with color_cols[i]:
                st.markdown(
                    f'<div style="background-color: {color}; height: 40px; border-radius: 4px; border: 1px solid #ddd; box-shadow: 0 2px 4px rgba(0,0,0,0.1);"></div>', 
                    unsafe_allow_html=True
                )
                st.caption(f"`{color}`")
            
        st.button("← Reset All Search", on_click=clear_all)

    with col_details:
        st.markdown("### ✨ Design Elements Detected In This Space")
        st.caption("Click any individual element crop below to find matches across our entire catalog.")
        
        if not isinstance(st.session_state.active_seed, Image.Image):
            detected_crops = extract_design_elements(st.session_state.active_seed)
            
            if detected_crops:
                crop_cols = st.columns(len(detected_crops))
                for idx, (label, crop_img) in enumerate(detected_crops):
                    with crop_cols[idx]:
                        st.image(crop_img, use_container_width=True, caption=label)
                        # UPGRADE: Isolate button now uses the callback
                        st.button("Isolate", key=f"crop_btn_{idx}", on_click=set_seed, args=(crop_img,))
            else:
                st.info("No distinct standalone design elements isolated. Matching using holistic view:")
        else:
            st.info("Currently viewing isolated search. Reset to pick a new image.")
            
    # Multimodal Routing Logic
    if query:
        st.info(f"✨ Applying text modifier: '{query}' to active image.")
        # Slight bias to text so the engine actively searches for the new concept
        distances, indices = get_multimodal_matches(query, st.session_state.active_seed, text_weight=0.6)
    else:
        distances, indices = get_image_matches(st.session_state.active_seed)
    
else:
    # --- THE TASTE GRAPH (Personalized Home Page) ---
    if len(st.session_state.taste_profile) > 0:
        col_title, col_btn = st.columns([4, 1])
        with col_title:
            st.markdown("### 🔮 Your Personalized Taste Graph")
            st.caption(f"Based on the {len(st.session_state.taste_profile)} spaces and elements you've interacted with this session.")
        with col_btn:
            st.button("🗑️ Clear History", on_click=nuke_history)
            
# THE MATH: Average all the vectors in their history together
        stacked_vectors = np.vstack(st.session_state.taste_profile)
        mean_vector = np.mean(stacked_vectors, axis=0)
        mean_vector = mean_vector / np.linalg.norm(mean_vector) 
        
        # Reshape the 1D flat array back into a 2D matrix for FAISS
        mean_vector = mean_vector.reshape(1, -1)
        
        # Catch the raw 2D outputs, then peel off the first row [0] for the UI loop
        raw_distances, raw_indices = index.search(mean_vector.astype('float32'), 12)
        distances = raw_distances[0]
        indices = raw_indices[0]
        
    # --- COLD START (Random Home Page) ---
    else:
        st.markdown("### 🎲 Explore the Catalog")
        st.caption("Click any image to start building your personalized Taste Graph.")
        if "random_indices" not in st.session_state:
            st.session_state.random_indices = random.sample(range(len(image_paths)), min(12, len(image_paths)))
        indices = st.session_state.random_indices
        distances = [0] * len(indices)

# --- 8. THE GRID RENDERER ---
st.markdown("---")
cols = st.columns(4)
for i, (dist, idx) in enumerate(zip(distances, indices)):
    
    # THE FIX: Strip the local PC path and build a safe Cloud path
    raw_path = image_paths[idx]
    filename = os.path.basename(raw_path) # Extracts just the 'image_name.jpg'
    img_path = os.path.join(DB_DIR, "raw", filename) # Glues it to the dynamic cloud folder
    
    if st.session_state.active_seed == img_path:
        continue
        
    col = cols[i % 4]
    with col:
        st.image(Image.open(img_path), use_container_width=True)
        # UPGRADE: Grid button now uses the callback
        st.button("🔍 View Details", key=f"grid_btn_{idx}_{i}", on_click=set_seed, args=(img_path,))
