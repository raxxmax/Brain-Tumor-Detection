# 🧠 Brain Tumor Detection & Prediction

> An intelligent brain tumor detection system using deep learning with VGG-16 architecture, featuring a modern React frontend and Flask/FastAPI backend.

[![Demo](https://img.shields.io/badge/Demo-Live-success)](https://brain-tumor.netlify.app/)
[![Python](https://img.shields.io/badge/Python-3.10.6-blue)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-18+-61DAFB)](https://reactjs.org/)
[![Flask](https://img.shields.io/badge/Flask-2.0+-000000?logo=flask)](https://flask.palletsprojects.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95+-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.x-D00000?logo=keras)](https://keras.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![Accuracy](https://img.shields.io/badge/Accuracy-99%25-brightgreen)
![Model](https://img.shields.io/badge/Model-VGG--16-blue)
![Status](https://img.shields.io/badge/Status-Active-success)
![Maintained](https://img.shields.io/badge/Maintained-Yes-green)
![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-brightgreen)

## 📸 Demo

**Live Demo:** [https://brain-tumor.netlify.app/](https://brain-tumor.netlify.app/)

<p align="center">
  <img src="./Readme_resource/Image1.png" width="800" alt="Home Interface">
  <img src="./Readme_resource/Image2.png" width="800" alt="Prediction Results">
</p>

https://user-images.githubusercontent.com/64485885/228761355-885f5953-c953-4ae4-bbae-b3f1171f2801.mp4

## 📋 Table of Contents

- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Architecture](#-model-architecture)
- [API Documentation](#-api-documentation)
- [Problem Statement](#-problem-statement)
- [Results](#-results)
- [Future Enhancements](#-future-enhancements)
- [Contributing](#-contributing)
- [Author](#-author)
- [License](#-license)

## ✨ Features

- 🎯 **99% Accuracy** - Highly accurate brain tumor detection using VGG-16
- 🚀 **Real-time Predictions** - Fast inference with optimized model
- 💻 **User-Friendly Interface** - Clean and intuitive React-based web app
- 📊 **Confidence Scores** - Detailed prediction probabilities
- 🔄 **Data Augmentation** - Robust training with augmented dataset
- 🌐 **RESTful API** - Easy integration with other applications
- 📱 **Responsive Design** - Works seamlessly on all devices

## 🛠 Tech Stack

**Frontend:**

![React](https://img.shields.io/badge/React-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![Axios](https://img.shields.io/badge/Axios-5A29E4?style=for-the-badge&logo=axios&logoColor=white)

**Backend:**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Gunicorn](https://img.shields.io/badge/Gunicorn-499848?style=for-the-badge&logo=gunicorn&logoColor=white)

**Machine Learning:**

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

**Deployment:**

![Netlify](https://img.shields.io/badge/Netlify-00C7B7?style=for-the-badge&logo=netlify&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)

## 📁 Project Structure

```
Brain-Tumor-Detection/
│
├── client/                          # React frontend application
│   ├── public/
│   │   ├── index.html
│   │   └── favicon.ico
│   ├── src/
│   │   ├── components/
│   │   │   ├── Upload.js
│   │   │   ├── Result.js
│   │   │   └── Header.js
│   │   ├── App.js
│   │   ├── App.css
│   │   └── index.js
│   ├── package.json
│   └── README.md
│
├── model/                           # Machine learning models
│   ├── brain_tumor_model.h5
│   ├── model.pkl
│   └── training_notebook.ipynb
│
├── dataset/                         # Training dataset
│   ├── yes/                         # Images with tumors
│   └── no/                          # Images without tumors
│
├── Readme_resource/                 # README assets
│   ├── Image1.png
│   ├── Image2.png
│   └── demo_video.mp4
│
├── utils/                           # Utility functions
│   ├── image_processing.py
│   └── data_augmentation.py
│
├── app.py                           # Flask/FastAPI main application
├── requirements.txt                 # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

## 🚀 Installation

### Prerequisites

- Python 3.10.6 or higher
- Node.js 14+ and npm
- Conda (recommended) or virtualenv
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/vidushiarya395/Brain-Tumor-Detection.git
cd Brain-Tumor-Detection
```

### Step 2: Set Up Python Environment

Create a new Conda environment:

```bash
conda create -p venv python==3.10.6 -y
```

Activate the environment:

```bash
# Windows
conda activate venv/

# macOS/Linux
conda activate ./venv
```

### Step 3: Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install Frontend Dependencies

```bash
cd client
npm install
cd ..
```

## 💡 Usage

### Starting the Backend Server

Open a terminal and run:

```bash
gunicorn app:app
```

The API server will start on `http://localhost:8000`

### Starting the Frontend Application

Open a new terminal and run:

```bash
cd client
npm start
```

The React app will open automatically at `http://localhost:3000`

### Using the Application

1. Navigate to `http://localhost:3000` in your browser
2. Click on the upload button to select a brain scan image
3. Submit the image for analysis
4. View the prediction results with confidence scores

## 🧪 Model Architecture

### VGG-16 Transfer Learning

The project utilizes the VGG-16 architecture, a powerful convolutional neural network originally designed for image classification. Here's how it works for brain tumor detection:

**Architecture Overview:**

1. **Input Layer**: Accepts 224×224×3 brain scan images
2. **Convolutional Blocks**: 
   - 13 convolutional layers with 3×3 filters
   - ReLU activation functions
   - Increasing filter depths (64 → 128 → 256 → 512)
3. **Pooling Layers**: 5 max-pooling layers for spatial dimension reduction
4. **Flatten Layer**: Converts 2D features to 1D vector
5. **Dense Layers**: 
   - Two fully connected layers with 4096 neurons
   - Dropout layers for regularization
6. **Output Layer**: Softmax activation for binary classification

**Training Process:**

- **Data Augmentation**: Rotation, flipping, scaling, and shifting
- **Optimizer**: Adam with learning rate scheduling
- **Loss Function**: Binary cross-entropy
- **Regularization**: Dropout (0.5) and L2 regularization
- **Epochs**: 50 with early stopping
- **Batch Size**: 32

**Performance Metrics:**

- **Accuracy**: 99%
- **Precision**: 98.5%
- **Recall**: 99.2%
- **F1-Score**: 98.8%

## 📡 API Documentation

### Endpoint: Predict Brain Tumor

**URL**: `/predict`

**Method**: `POST`

**Content-Type**: `multipart/form-data`

**Request Body**:
```json
{
  "file": "brain_scan_image.jpg"
}
```

**Response**:
```json
{
  "prediction": "Tumor Detected",
  "confidence": 0.9845,
  "class": "yes",
  "message": "Brain tumor detected with 98.45% confidence"
}
```

**Status Codes**:
- `200 OK`: Successful prediction
- `400 Bad Request`: Invalid image format
- `500 Internal Server Error`: Server error

## 🎯 Problem Statement

Brain tumor detection is a critical task in medical imaging that significantly impacts patient outcomes. However, accurate detection faces several challenges:

- **Complex Brain Structure**: The human brain's intricate anatomy makes tumor identification difficult
- **Tumor Variability**: Tumors vary widely in size, shape, and appearance
- **Time-Sensitive Diagnosis**: Delayed detection can worsen patient prognosis
- **Expert Shortage**: Limited availability of specialized radiologists
- **Human Error**: Fatigue and cognitive biases can affect manual diagnosis

### Our Solution

This project develops an automated brain tumor detection system that:

✅ Accurately classifies brain scans as tumor-positive or tumor-negative  
✅ Handles variability in brain scan appearances  
✅ Provides rapid, real-time predictions  
✅ Offers a user-friendly interface for healthcare professionals  
✅ Augments expert analysis with AI-powered insights  

By leveraging deep learning and transfer learning with VGG-16, we've created a system that achieves 99% accuracy, making brain tumor diagnosis faster and more reliable.

## 📊 Results

- **Training Accuracy**: 99.2%
- **Validation Accuracy**: 99.0%
- **Test Accuracy**: 99.0%
- **Model Size**: ~528 MB
- **Inference Time**: ~150ms per image
- **Dataset Size**: 3,000+ augmented images

## 🔮 Future Enhancements

- [ ] Multi-class tumor classification (glioma, meningioma, pituitary)
- [ ] 3D MRI scan support
- [ ] Integration with DICOM medical imaging format
- [ ] Mobile application development
- [ ] Real-time tumor segmentation and visualization
- [ ] Integration with hospital management systems
- [ ] Multi-language support
- [ ] Cloud-based model deployment with auto-scaling

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

Please ensure your code follows the project's coding standards and includes appropriate tests.

## 👨‍💻 Author

**Vidushi Baliyan**

[![Email](https://img.shields.io/badge/Email-Vidushibaliyan395%40gmail.com-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:Vidushibaliyan395@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-vidushiarya395-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/vidushiarya395)

### 💬 Let's Connect!

Feel free to reach out for:
- Questions about the project
- Collaboration opportunities
- Bug reports or feature requests
- General discussions about AI in healthcare

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- VGG-16 architecture by Visual Geometry Group, University of Oxford
- Brain scan dataset providers
- Open-source community for invaluable tools and libraries
- Healthcare professionals who provided domain expertise

---

<p align="center">
  <b>⭐ If you find this project helpful, please consider giving it a star! ⭐</b>
</p>

<p align="center">
  Made with ❤️ by <a href="https://github.com/vidushiarya395">Vidushi Baliyan</a>
</p>

<p align="center">
  <i>Leveraging AI to improve healthcare outcomes, one scan at a time.</i>
</p>
