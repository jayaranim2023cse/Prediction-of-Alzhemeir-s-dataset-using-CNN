import numpy as np
import nibabel as nib
import cv2
import networkx as nx
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Try importing nilearn and skimage, fallback if not available
try:
    from nilearn import image as nimg
    from nilearn.connectome import ConnectivityMeasure
    NILEARN_AVAILABLE = True
except ImportError:
    print("Warning: nilearn not installed. fMRI processing will be skipped.")
    NILEARN_AVAILABLE = False

try:
    from skimage.feature import graycomatrix, graycoprops
    from skimage.measure import shannon_entropy
    SKIMAGE_AVAILABLE = True
except ImportError:
    print("Warning: scikit-image not installed. Image feature extraction will use fallback.")
    SKIMAGE_AVAILABLE = False

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("Warning: tensorflow not installed. Model training will fail.")
    TENSORFLOW_AVAILABLE = False

# Validate image paths
def validate_image_path(image_path):
    """Validate image file path and format."""
    if not os.path.exists(image_path):
        print(f"Warning: Image path does not exist: {image_path}")
        return False
    if not (image_path.endswith('.png') or image_path.endswith('.nii') or image_path.endswith('.nii.gz')):
        print(f"Warning: Unsupported image format: {image_path}. Must be .png, .nii, or .nii.gz")
        return False
    return True

# Load and preprocess image
def load_image(image_path):
    """Load and normalize image (PNG or NIfTI)."""
    if not validate_image_path(image_path):
        return np.zeros((128, 128))
    try:
        if image_path.endswith('.png'):
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Failed to load PNG image: {image_path}")
            img = cv2.resize(img, (128, 128)) / 255.0
        else:  # NIfTI
            img = nib.load(image_path).get_fdata()
            if len(img.shape) == 3:  # Select middle slice if 3D
                img = img[:, :, img.shape[2] // 2]
            img = cv2.resize(img, (128, 128))
            img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        return img
    except Exception as e:
        print(f"Error loading {image_path}: {e}")
        return np.zeros((128, 128))

# Extract features from a 2D image
def extract_image_features(img):
    """Extract texture and intensity features from a 2D image."""
    if not SKIMAGE_AVAILABLE:
        print("Warning: Using fallback features due to missing scikit-image")
        return np.zeros(52)  # Dummy array (50 histogram + 1 contrast + 1 entropy)
    try:
        hist, _ = np.histogram(img, bins=50, density=True)
        img_uint8 = (img * 255).astype(np.uint8)
        glcm = graycomatrix(img_uint8, distances=[1], angles=[0], levels=256)
        contrast = graycoprops(glcm, 'contrast')[0, 0]
        entropy = shannon_entropy(img_uint8)
        return np.concatenate([hist, [contrast, entropy]])
    except Exception as e:
        print(f"Error extracting image features: {e}")
        return np.zeros(52)

# Extract features from axial, sagittal, coronal views
def extract_view_features(axial_path, sagittal_path, coronal_path):
    """Extract features from axial, sagittal, and coronal images."""
    axial_img = load_image(axial_path)
    sagittal_img = load_image(sagittal_path)
    coronal_img = load_image(coronal_path)
    axial_features = extract_image_features(axial_img)
    sagittal_features = extract_image_features(sagittal_img)
    coronal_features = extract_image_features(coronal_img)
    return np.concatenate([axial_features, sagittal_features, coronal_features])

# Process rs-fMRI for hyperconnectivity
def process_rs_fmri(fmri_path):
    """Compute functional connectivity matrix from rs-fMRI."""
    if not NILEARN_AVAILABLE:
        print(f"Skipping fMRI processing for {fmri_path}: nilearn not available")
        return np.random.rand(90, 90)  # Fallback synthetic matrix
    try:
        fmri_img = nib.load(fmri_path)
        fmri_img = nimg.smooth_img(fmri_img, fwhm=6)
        from nilearn import datasets
        atlas = datasets.fetch_atlas_aal()
        connectivity = ConnectivityMeasure(kind='correlation')
        time_series = connectivity.fit_transform([fmri_img], atlas.maps)
        return time_series[0]
    except Exception as e:
        print(f"Error processing {fmri_path}: {e}")
        return np.random.rand(90, 90)  # Fallback synthetic matrix

# Construct graph and extract hyperconnectivity features
def extract_hyperconnectivity_features(connectivity_matrix):
    """Create graph and extract features."""
    try:
        G = nx.Graph()
        num_nodes = connectivity_matrix.shape[0]
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if abs(connectivity_matrix[i, j]) > 0.5:
                    G.add_edge(i, j, weight=connectivity_matrix[i, j])
        degree = np.array(list(dict(G.degree()).values()))
        clustering = np.array(list(nx.clustering(G).values()))
        centrality = np.array(list(nx.betweenness_centrality(G).values()))
        global_efficiency = nx.global_efficiency(G)
        return np.concatenate([degree, clustering, centrality, [global_efficiency]])
    except Exception as e:
        print(f"Error extracting hyperconnectivity features: {e}")
        return np.zeros(271)  # Dummy array (90+90+90+1)

# Compute longitudinal features
def compute_longitudinal_features(features_list, time_points):
    """Calculate change rates between time points."""
    try:
        change_rates = []
        for i in range(1, len(features_list)):
            delta = (features_list[i] - features_list[i-1]) / (time_points[i] - time_points[i-1])
            change_rates.append(delta)
        return np.concatenate(change_rates) if change_rates else np.zeros(len(features_list[0]))
    except Exception as e:
        print(f"Error computing longitudinal features: {e}")
        return np.zeros(len(features_list[0]))

# Aggregate features
def aggregate_features(view_features, hyperconnectivity_features, demographic_data, longitudinal_features):
    """Combine view, hyperconnectivity, demographic, and longitudinal features."""
    try:
        return np.concatenate([view_features, hyperconnectivity_features, demographic_data, longitudinal_features])
    except Exception as e:
        print(f"Error aggregating features: {e}")
        return np.zeros(159 + 271 + 3 + 159)  # 159 view + 271 hyperconn + 3 demo + 159 long

# Load longitudinal ADNI dataset with view and fMRI paths
def load_adni_longitudinal_dataset(data_dir, metadata_file):
    """Load longitudinal ADNI data with paths for axial, sagittal, coronal, and fMRI images."""
    try:
        metadata = pd.read_csv(metadata_file)
    except Exception as e:
        print(f"Error reading CSV {metadata_file}: {e}")
        return {}, {'CN': 0, 'EMCI': 1, 'LMCI': 2, 'AD': 3}
    
    categories = {'CN': 0, 'EMCI': 1, 'LMCI': 2, 'AD': 3}
    subjects_data = {}
    
    required_columns = ['PTID', 'VISCODE', 'DX', 'AGE', 'PTGENDER', 'MMSE', 'axial_path', 'sagittal_path', 'coronal_path', 'fmri_path']
    if not all(col in metadata.columns for col in required_columns):
        print(f"Error: Metadata CSV must contain columns: {', '.join(required_columns)}")
        return {}, categories
    
    for ptid, group in metadata.groupby('PTID'):
        time_points = []
        X_subject, y_subject = [], []
        for _, row in group.sort_values('VISCODE').iterrows():
            diagnosis = row['DX']
            if diagnosis not in categories:
                print(f"Skipping {ptid} at {row['VISCODE']}: Invalid diagnosis {diagnosis}")
                continue
            visit = row['VISCODE']
            axial_path = os.path.join(data_dir, row['axial_path'])
            sagittal_path = os.path.join(data_dir, row['sagittal_path'])
            coronal_path = os.path.join(data_dir, row['coronal_path'])
            fmri_path = os.path.join(data_dir, row['fmri_path'])
            
            demographic_data = np.array([row['AGE'], 1 if row['PTGENDER'] == 'Male' else 0, row.get('MMSE', 30)])
            
            try:
                if not all(validate_image_path(p) for p in [axial_path, sagittal_path, coronal_path, fmri_path]):
                    print(f"Skipping {ptid} at {visit}: Invalid image paths")
                    continue
                view_features = extract_view_features(axial_path, sagittal_path, coronal_path)
                connectivity_matrix = process_rs_fmri(fmri_path)
                hyperconnectivity_features = extract_hyperconnectivity_features(connectivity_matrix)
                time_points.append(0 if visit == 'bl' else int(visit[1:]) / 12.0)
                X_subject.append((view_features, hyperconnectivity_features, demographic_data))
                y_subject.append(categories[diagnosis])
            except Exception as e:
                print(f"Error processing {ptid} at {visit}: {e}")
        
        if len(X_subject) > 1:  # Only include subjects with multiple time points
            subjects_data[ptid] = {'features': X_subject, 'labels': y_subject, 'time_points': time_points}
    
    return subjects_data, categories

# Build and train neural network with Adam optimizer
def build_and_evaluate_model(X, y, categories):
    """Train and evaluate a neural network with Adam optimizer."""
    if not TENSORFLOW_AVAILABLE:
        print("Error: tensorflow not installed. Cannot train model.")
        return None, None
    if len(X) == 0:
        print("No data to train model. Check input data.")
        return None, None
    
    # Standardize features
    scaler = StandardScaler()
    try:
        X_scaled = scaler.fit_transform(X)
    except Exception as e:
        print(f"Error scaling features: {e}")
        return None, None
    
    # Build neural network
    model = Sequential([
        Dense(128, activation='relu', input_shape=(X.shape[1],)),
        Dense(64, activation='relu'),
        Dense(len(categories), activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # Split data for validation
    try:
        X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=16, verbose=0)
        val_accuracy = model.evaluate(X_val, y_val, verbose=0)[1]
        print(f"Validation accuracy: {val_accuracy:.2f}")
    except Exception as e:
        print(f"Error training model: {e}")
        return None, None
    
    return model, scaler

# Visualize images, connectivity, and trends
def visualize_images_and_trends(ptid, axial_path, sagittal_path, coronal_path, fmri_path, time_points, predictions, categories, view_features):
    """Visualize images, connectivity matrix, and prediction trends."""
    try:
        # Visualize images
        axial_img = load_image(axial_path)
        sagittal_img = load_image(sagittal_path)
        coronal_img = load_image(coronal_path)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(axial_img, cmap='gray')
        axes[0].set_title(f"{ptid} - Axial")
        axes[1].imshow(sagittal_img, cmap='gray')
        axes[1].set_title(f"{ptid} - Sagittal")
        axes[2].imshow(coronal_img, cmap='gray')
        axes[2].set_title(f"{ptid} - Coronal")
        plt.savefig(f"{ptid}_views.png")
        plt.close()
        
        # Visualize connectivity matrix
        connectivity_matrix = process_rs_fmri(fmri_path)
        plt.figure(figsize=(8, 6))
        sns.heatmap(connectivity_matrix, cmap='viridis')
        plt.title(f"{ptid} - Functional Connectivity")
        plt.savefig(f"{ptid}_connectivity.png")
        plt.close()
        
        # Plot prediction progression
        plt.figure(figsize=(10, 6))
        plt.plot(time_points, [list(categories.keys())[p] for p in predictions], marker='o')
        plt.title(f"Prediction Progression for {ptid}")
        plt.xlabel("Time (Years)")
        plt.ylabel("Predicted Diagnosis")
        plt.savefig(f"{ptid}_progression.png")
        plt.close()
        
        # Plot feature trend (axial contrast)
        axial_contrast = [f[0][50] for f in view_features]  # Contrast at index 50
        plt.figure(figsize=(10, 6))
        plt.plot(time_points, axial_contrast, marker='o', color='orange')
        plt.title(f"Axial Contrast Change for {ptid}")
        plt.xlabel("Time (Years)")
        plt.ylabel("GLCM Contrast")
        plt.savefig(f"{ptid}_contrast_trend.png")
        plt.close()
    except Exception as e:
        print(f"Error generating visualizations for {ptid}: {e}")

# Generate report
def generate_report(subjects_data, model, scaler, categories, data_dir):
    """Generate Markdown report for longitudinal multi-view analysis."""
    if not subjects_data or model is None or scaler is None:
        print("Cannot generate report: No data or model available")
        return None
    
    markdown = """
# ADNI Longitudinal MRI Classification Report (Multi-View with Hyperconnectivity)
## Summary
- *Subjects Processed*: {}
- *Classes*: {}

## Per-Subject Longitudinal Analysis
| Subject ID | Time Points | True Labels | Predicted Labels | Progression Notes |
|------------|-------------|-------------|------------------|-------------------|
""".format(len(subjects_data), ', '.join(categories.keys()))
    
    X_all, y_all = [], []
    for ptid, data in subjects_data.items():
        time_points = data['time_points']
        features_list = [(f[0], f[1], f[2]) for f in data['features']]
        labels = data['labels']
        
        # Compute longitudinal features
        view_features = [f[0] for f in features_list]
        longitudinal_features = compute_longitudinal_features(view_features, time_points)
        
        # Predict for each time point
        predictions = []
        for i, (view, hyperconn, demo) in enumerate(features_list):
            feature_vector = aggregate_features(view, hyperconn, demo, longitudinal_features)
            X_all.append(feature_vector)
            y_all.append(labels[i])
            try:
                feature_vector_scaled = scaler.transform([feature_vector])
                pred = np.argmax(model.predict(feature_vector_scaled, verbose=0), axis=1)[0]
                predictions.append(pred)
            except Exception as e:
                print(f"Error predicting for {ptid}: {e}")
                predictions.append(0)  # Fallback to CN
        
        # Visualize images and trends (for last time point)
        try:
            metadata = pd.read_csv(metadata_file)
            row = metadata[(metadata['PTID'] == ptid) & (metadata['VISCODE'] == ('bl' if time_points[-1] == 0 else f"m{int(time_points[-1] * 12):02d}"))].iloc[0]
            axial_path = os.path.join(data_dir, row['axial_path'])
            sagittal_path = os.path.join(data_dir, row['sagittal_path'])
            coronal_path = os.path.join(data_dir, row['coronal_path'])
            fmri_path = os.path.join(data_dir, row['fmri_path'])
            visualize_images_and_trends(ptid, axial_path, sagittal_path, coronal_path, fmri_path, time_points, predictions, categories, features_list)
        except Exception as e:
            print(f"Error visualizing for {ptid}: {e}")
        
        # Progression notes
        progression = "Stable" if len(set(predictions)) == 1 else "Progression to " + list(categories.keys())[predictions[-1]]
        true_labels = ', '.join([list(categories.keys())[l] for l in labels])
        pred_labels = ', '.join([list(categories.keys())[p] for p in predictions])
        time_points_str = ', '.join([f"{t:.1f}y" for t in time_points])
        markdown += f"| {ptid} | {time_points_str} | {true_labels} | {pred_labels} | {progression} |\n"
    
    # Model performance
    try:
        X_all, y_all = np.array(X_all), np.array(y_all)
        X_scaled = scaler.transform(X_all)
        y_pred = np.argmax(model.predict(X_scaled, verbose=0), axis=1)
        report = classification_report(y_all, y_pred, target_names=categories.keys(), output_dict=True)
        
        markdown += f"""
## Model Performance
- *Validation Accuracy*: Reported during training

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
"""
        for cls in categories.keys():
            markdown += f"| {cls} | {report[cls]['precision']:.2f} | {report[cls]['recall']:.2f} | {report[cls]['f1-score']:.2f} | {report[cls]['support']} |\n"
    except Exception as e:
        print(f"Error generating model performance metrics: {e}")
        markdown += "\n## Model Performance\n- *Error*: Could not compute performance metrics\n"
    
    markdown += """
## Visualizations
- Per-subject view images: <PTID>_views.png
- Per-subject connectivity matrix: <PTID>_connectivity.png
- Per-subject prediction progression: <PTID>_progression.png
- Per-subject axial contrast trend: <PTID>_contrast_trend.png
- Confusion Matrix: confusion_matrix.png
"""
    
    try:
        cm = confusion_matrix(y_all, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=categories.keys(), yticklabels=categories.keys())
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.savefig('confusion_matrix.png')
        plt.close()
    except Exception as e:
        print(f"Error generating confusion matrix: {e}")
    
    try:
        with open('multi_view_hyperconnectivity_report.md', 'w') as f:
            f.write(markdown)
    except Exception as e:
        print(f"Error saving report: {e}")
    
    return model

# Main pipeline
def classify_adni_multi_view_hyperconnectivity(data_dir, metadata_file):
    """Process longitudinal ADNI data with axial, sagittal, coronal, and fMRI paths."""
    subjects_data, categories = load_adni_longitudinal_dataset(data_dir, metadata_file)
    
    if not subjects_data:
        print("No subjects with multiple time points found")
        return None, categories
    
    # Collect all features for training
    X_all, y_all = [], []
    for ptid, data in subjects_data.items():
        time_points = data['time_points']
        features_list = [(f[0], f[1], f[2]) for f in data['features']]
        labels = data['labels']
        view_features = [f[0] for f in features_list]
        longitudinal_features = compute_longitudinal_features(view_features, time_points)
        for i, (view, hyperconn, demo) in enumerate(features_list):
            feature_vector = aggregate_features(view, hyperconn, demo, longitudinal_features)
            X_all.append(feature_vector)
            y_all.append(labels[i])
    
    # Train model
    model, scaler = build_and_evaluate_model(np.array(X_all), np.array(y_all), categories)
    
    # Generate report
    model = generate_report(subjects_data, model, scaler, categories, data_dir)
    
    return model, categories

# Example usage
if _name_ == "_main_":
    data_dir = r"C:\Users\Jayaprakash\Desktop\ADNI DATA\Sample"
    metadata_file = r"C:\Users\Jayaprakash\Desktop\ADNI DATA\Sample\CSV\adni_metadata.csv"
    try:
        model, categories = classify_adni_multi_view_hyperconnectivity(data_dir, metadata_file)
        print("Multi-view longitudinal analysis with hyperconnectivity complete. Report saved as 'multi_view_hyperconnectivity_report.md'")
    except Exception as e:
        print(f"Error running pipeline: {e}")
