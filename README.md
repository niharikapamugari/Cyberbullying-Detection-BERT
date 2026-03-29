🚀 Cyberbullying Detection using ML & BERT
A context-aware cyberbullying detection system designed to identify both obvious and subtle forms of toxic language using a combination of machine learning models and BERT.
📌 Overview
Toxicity online isn’t always direct. A lot of harmful content comes in the form of sarcasm, indirect insults, or manipulative language like gaslighting.
This project focuses on capturing those nuances by combining traditional NLP techniques with modern transformer-based models.
The system was built as a research-oriented project, exploring how different models perform on real-world toxic comment data, and how we can improve detection beyond keyword-based approaches.
🧠 What this project does
Builds a complete NLP pipeline from data analysis to deployment
Compares multiple ML models (Logistic Regression, SVM, Naive Bayes, XGBoost)
Fine-tunes a BERT model for better contextual understanding
Uses custom data augmentation to include subtle cyberbullying patterns
Performs detailed error analysis to understand model weaknesses
Deploys a simple interface for real-time predictions using Streamlit
⚙️ Tech Stack
Language: Python
Machine Learning: Logistic Regression, SVM, Naive Bayes, XGBoost
Deep Learning: BERT (Transformers)
NLP Techniques: TF-IDF, text preprocessing
Libraries: Scikit-learn, HuggingFace Transformers, Pandas, NumPy
Visualization: Matplotlib, Seaborn
Deployment: Streamlit
📊 Model Performance
Model	F1 Score
Logistic Regression	~0.74
SVM (Tuned)	~0.76
XGBoost	~0.75
BERT	0.92+

The significant improvement with BERT highlights how important context understanding is when dealing with cyberbullying.

🔍 Error Analysis
Even with strong performance, the model struggles with subtle language.

Example:
"Congrats on making it worse again."

Prediction: Not Toxic (0.93)
Actual: Toxic (implicit sarcasm)

Insight:
The model tends to rely more on explicit signals and may miss sarcasm or indirect toxicity.

⚠️ Limitations
Difficulty detecting sarcasm and passive-aggressive tone
Context-dependent toxicity can still be misclassified
Dataset is more biased toward explicit toxic language
🚀 Future Improvements
Add a dedicated sarcasm detection component
Extend to multi-label classification (toxicity + emotion + intent)
Improve dataset with more subtle, real-world examples
Integrate explainability tools like LIME or SHAP
🧪 How to Run
git clone https://github.com/niharikapamugari/your-repo-name  
cd your-repo-name  
pip install numpy pandas scikit-learn matplotlib seaborn streamlit transformers torch xgboost  
streamlit run app.py  
💡 Sample Output

Input:
It's all in your head.

Output:
Not Toxic (0.83)
Gaslighting detected
👩‍💻 Author

Niharika Pamugari
GitHub: https://github.com/niharikapamugari

⭐ If you found this project useful or interesting, feel free to star the repository!
