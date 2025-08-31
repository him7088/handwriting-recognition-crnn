# Handwriting Recognition with a CRNN in PyTorch

This project is a complete, end-to-end implementation of a Convolutional Recurrent Neural Network (CRNN) to recognize handwritten text from images. The system is built using PyTorch and includes a full pipeline for data preprocessing, model training, and prediction, all showcased through a simple Flask web application.

## 🌟 Features

* **CRNN Architecture**: A deep learning model combining a VGG-style CNN for visual feature extraction and a bidirectional LSTM for sequence modeling.
* **Data Augmentation**: Robust training using `torchvision.transforms`, including random rotations, affine transforms, and random erasing to improve model generalization.
* **Advanced Decoding**: Implements both a fast **CTC Greedy Decode** and a more accurate **CTC Beam Search Decode** for inference.
* **Text Correction**: Integrates `pyspellchecker` and `language-tool-python` for post-processing and improving the raw model output.
* **Web Interface**: A simple Flask application to upload an image and get a live prediction.
* **Comprehensive Training**: The training script includes validation loops, metric tracking (WER/CER), learning rate scheduling, and model checkpointing.

## 🖼️ Demo & Visuals

Here is the model architecture generated using `torchview`.


*(This is your `crnn_torchview.gv.png` file)*

The model was trained for over 40 epochs, showing a consistent decrease in error rates and an increase in accuracy.


*(Generate this image using your `graph.py` script and save it as `training_metrics.png`)*

## 🛠️ Tech Stack

* **Framework**: PyTorch
* **Libraries**: OpenCV, Pillow, NumPy, Pandas
* **Web App**: Flask
* **Tools**: Jiwer (for WER/CER), Tqdm, Matplotlib, Torchview
* **Post-processing**: Pyspellchecker, Language-Tool-Python

## ⚙️ Setup and Installation

Follow these steps to set up the project locally.

**1. Clone the repository:**
```bash
git clone [https://github.com/your-github-username/your-repo-name.git](https://github.com/your-github-username/your-repo-name.git)
cd your-repo-name
```

**2. Create a virtual environment and install dependencies:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows, use: venv\Scripts\activate
pip install -r requirements.txt
```

**3. Download the Dataset:**
This model was trained on the **IAM Handwriting Dataset**. You can access it from the [official source](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database). Please download it and place the `words` folder and `words.txt` file inside a `data/` directory at the root of the project.

**4. Get the Pre-trained Model:**
The trained model weights (`best_model_acc.pth`) are tracked using Git LFS. Ensure you have Git LFS installed (`git lfs install`). When you clone the repository, the model file should be downloaded automatically.

## ▶️ Usage

### Training the Model

To retrain the model from scratch, run the `train.py` script. You can configure the parameters using command-line arguments.

```bash
python train.py --data_path ./data --epochs 50 --batch_size 32
```

### Making a Prediction

To predict text from a single image using the command line:

```bash
python predict.py --image_path /path/to/your/image.png --model_path ./saved_models/best_model_acc.pth
```

### Running the Web App

To start the Flask server for the interactive demo:

```bash
python app.py
```
Then, open your web browser and go to `http://127.0.0.1:5000`.

## 📈 Results

The model achieved the following performance on the validation set after 43 epochs of training:

* **Validation Loss**: 0.6678
* **Word Error Rate (WER)**: 43.86%
* **Character Error Rate (CER)**: 20.96%
* **Exact Word Match Accuracy**: 56.14%

*(These results were extracted from your `graph.py` training log.)*

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.