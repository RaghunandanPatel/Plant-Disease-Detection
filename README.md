# Plant Leaf Disease Detection using MobileNetV2

A deep-learning image-classification prototype for **10 tomato leaf classes** from PlantVillage. It uses TensorFlow/Keras transfer learning with MobileNetV2 and a Streamlit interface.

## Project contents
- `notebooks/Plant_Leaf_Disease_Detection_MobileNetV2.ipynb` — Google Colab training notebook
- `app.py` — Streamlit prediction interface
- `requirements.txt` — app dependencies
- `presentation/` — editable 7-slide PowerPoint template
- `report/report.tex` — LaTeX report template
- `TEAM_TASKS.md` — suggested three-person work split

## Dataset
TensorFlow Datasets PlantVillage: https://www.tensorflow.org/datasets/catalog/plant_village

The full dataset contains 54,303 images across 38 classes. The starter notebook filters the ten tomato classes and samples up to 12,000 images for a shorter initial experiment.

## Train in Google Colab
1. Open the `.ipynb` file in Google Colab.
2. Select Runtime → Change runtime type → T4 GPU if available.
3. Run all cells in order.
4. The final cell downloads `plant_leaf_model_bundle.zip`.
5. Extract it. Put `plant_leaf_model.keras` and `class_names.json` beside `app.py`.

## Run the live demo locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## GitHub upload
Create a new public or private repository, then upload this folder. Do not upload large model weights unless your instructor requests them; use GitHub Releases or cloud storage for large artifacts if needed.

## Limitations
- This is a 10-class tomato classifier, not a universal plant disease detector.
- PlantVillage images are largely captured under controlled conditions; field-photo accuracy can be lower.
- A confidence score is not a calibrated guarantee.
- The app is an educational decision-support prototype, not professional diagnosis.
- Replace all PPT/report placeholders with results from your own executed experiment. Never invent metrics.
