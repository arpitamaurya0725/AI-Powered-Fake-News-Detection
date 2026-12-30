***# AI-Powered Fake News Detection \& Credibility Analysis System***



***An ML-based web application that analyzes news text and classifies it as \*\*Fake\*\* or \*\*Real\*\* using Natural Language Processing (NLP) and Machine Learning.***



***## Project Overview***



***The system uses TF-IDF (Term Frequency–Inverse Document Frequency) for text feature extraction and Logistic Regression for classification. It provides prediction results through an interactive Streamlit web application.***



***## Key Features***



***- Fake and Real news classification.***

***- NLP-based text preprocessing.***

***- TF-IDF feature extraction.***

***- Logistic Regression classification model.***

***- Prediction confidence display.***

***- Uncertain classification when confidence is below 65%.***

***- Interactive Streamlit interface.***



***## Technologies Used***



***- Python***

***- Streamlit***

***- Pandas***

***- Scikit-learn***

***- TF-IDF Vectorizer***

***- Logistic Regression***

***- Joblib***



***## Model Performance***



***- \*\*Reported evaluation accuracy:\*\* 99.06%***

***- \*\*Classification algorithm:\*\* Logistic Regression***

***- \*\*Feature extraction:\*\* TF-IDF***

***- \*\*Uncertainty threshold:\*\* 65%***



***\*Note: This accuracy is based on evaluation using the project dataset. It does not guarantee that a news article is factually true or false in the real world.\****



***## Project Structure***



***```text***

***Fake\_News\_Detection/***

***│***

***├── app.py***

***├── train\_model.py***

***├── evaluate\_model.py***

***├── requirements.txt***

***├── .gitignore***

***│***

***├── model/***

***│   ├── fake\_news\_model.pkl***

***│   └── tfidf\_vectorizer.pkl***

***│***

***└── dataset/***

&#x20;   ***├── Fake.csv***

&#x20;   ***└── True.csv***

***```***



***The dataset and virtual environment are excluded from this GitHub repository.***



***## Installation \& Setup***



***1. Clone the repository:***



***```bash***

***git clone https://github.com/arpitamaurya0725/AI-Powered-Fake-News-Detection.git***

***```***



***2. Navigate to the project directory:***



***```bash***

***cd AI-Powered-Fake-News-Detection***

***```***



***3. Install dependencies:***



***```bash***

***pip install -r requirements.txt***

***```***



***4. Run the Streamlit application:***



***```bash***

***streamlit run app.py***

***```***



***## Model Training***



***To retrain the model, place `Fake.csv` and `True.csv` inside the `dataset/` folder and run:***



***```bash***

***python train\_model.py***

***```***



***## Team***



***- Arpita Maurya***

***- Shreya***

***- Shilpa***



***## Disclaimer***



***This project is developed for educational purposes. Predictions are based on patterns learned from the training dataset and should not be treated as independent fact-checking or verification of news.***



***## Author***



***\*\*Arpita Maurya\*\****



***GitHub: \[@arpitamaurya0725](https://github.com/arpitamaurya0725)***

