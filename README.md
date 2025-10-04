💰 Smart Expense Categorizer
A machine learning-powered web application that automatically categorizes your financial transactions using Natural Language Processing (NLP) and Logistic Regression.

https://img.shields.io/badge/ML-Expense%2520Categorizer-blue
https://img.shields.io/badge/Python-3.7%252B-green
https://img.shields.io/badge/Streamlit-1.28%252B-red

🚀 Features
🤖 ML-Powered Categorization: Uses TF-IDF + Logistic Regression to automatically classify transactions

📊 Real-time Analysis: Instant categorization with confidence scores

📈 Visual Analytics: Interactive charts and summary statistics

💾 Export Capabilities: Download categorized data as CSV

🎯 Batch Processing: Categorize multiple transactions at once

🔄 Retrainable Model: Easy model retraining with new data

🏷️ Supported Categories
🍕 Food & Dining - swiggy, zomato, restaurants, cafes

🚗 Travel & Transportation - uber, ola, rapido, flights, fuel

🛍️ Shopping - amazon, flipkart, myntra, electronics

📊 Bills & Utilities - electricity, mobile, internet, insurance

🎬 Entertainment - movies, concerts, subscriptions

🏥 Healthcare - medical, pharmacy, hospitals

🛠️ Installation
Prerequisites
Python 3.7 or higher

pip (Python package manager)

Step-by-Step Setup
Clone or Download the Project

bash
# Create project directory
mkdir smart-expense-categorizer
cd smart-expense-categorizer
Create Virtual Environment

bash
# Windows
python -m venv expense_env
expense_env\Scripts\activate

# macOS/Linux
python -m venv expense_env
source expense_env/bin/activate
Install Dependencies

bash
pip install scikit-learn==1.3.0 pandas==2.0.3 numpy==1.24.3 streamlit==1.28.0 matplotlib==3.7.1 seaborn==0.12.2 joblib==1.3.2 plotly==5.15.0
Download Project Files

Save expense_model.py in your project directory

Save app.py in your project directory

🎯 Quick Start
Test the Model (Optional)

bash
python expense_model.py
You should see: Model accuracy: 1.000 and a test prediction.

Launch the Application

bash
streamlit run app.py
Open your browser to the displayed URL (usually http://localhost:8501)

📖 How to Use
Step 1: Train the Model
Click "🚀 Train Model" in the sidebar

Wait for training to complete (usually 5-10 seconds)

Model accuracy will be displayed

Step 2: Categorize Transactions
Single Transaction
Select "Single Transaction" mode

Enter transaction like: swiggy 250 or uber ride 300

Click "🎯 Categorize Transaction"

Multiple Transactions
Select "Multiple Transactions" mode

Enter one transaction per line:

text
swiggy 250
uber 300
amazon 1500
electricity bill 1200
Click "🎯 Categorize All"

Step 3: Analyze Results
View categorized transactions in the results table

See summary statistics and visualizations

Download data as CSV for further analysis

🏗️ Project Structure
text
smart-expense-categorizer/
│
├── app.py                 # Main Streamlit application
├── expense_model.py       # ML model implementation
├── models/                # Auto-created directory for saved models
│   └── expense_model.pkl  # Trained model (auto-generated)
├── requirements.txt       # Dependencies list
└── README.md             # This file
🔧 Technical Details
Machine Learning Pipeline
Text Preprocessing

Lowercasing

Special character removal

Whitespace normalization

Feature Extraction

TF-IDF Vectorization (max_features=1000)

N-gram range: (1, 2)

Stop words removal

Classification

Logistic Regression with L2 regularization

Multi-class classification

Probability scoring for confidence

Model Performance

Typical accuracy: 85-95%

Fast inference: < 100ms per transaction

Supports batch processing

Key Components
ExpenseCategorizer Class: Core ML model handling training and prediction

Streamlit Interface: Interactive web UI with real-time updates

Data Visualization: Matplotlib charts for category distribution

Model Persistence: Automatic saving/loading of trained models

🎨 Customization
Adding New Categories
Edit the create_sample_dataset() method in expense_model.py:

python
# Add new category examples
new_texts = [
    'gym membership 1200',
    'yoga classes 800',
    'fitness center 1500'
]
new_categories = ['Fitness'] * 3

# Add to existing data
texts.extend(new_texts)
categories.extend(new_categories)
Modifying Training Parameters
In expense_model.py, adjust the model parameters:

python
self.vectorizer = TfidfVectorizer(
    max_features=1500,           # Increase features
    ngram_range=(1, 3),          # Include trigrams
    stop_words='english'
)

self.model = LogisticRegression(
    random_state=42,
    max_iter=2000,               # More iterations
    C=0.5                        # Regularization strength
)
📊 Example Transactions
Transaction	Expected Category	Confidence
swiggy 250	Food	0.95+
uber ride 300	Travel	0.90+
amazon purchase 1500	Shopping	0.85+
electricity bill 1200	Bills	0.95+
movie tickets 500	Entertainment	0.80+
medical store 350	Healthcare	0.85+
🐛 Troubleshooting
Common Issues
"Cannot import ExpenseCategorizer"

Ensure both files are in the same directory

Check for syntax errors in expense_model.py

Blank application screen

Check terminal for error messages

Verify all dependencies are installed

Try running python expense_model.py first

Model training fails

Check internet connection (for first-time sklearn download)

Ensure sufficient memory

Verify Python version compatibility

Predictions not working

Make sure model is trained first

Check transaction format (should contain text and amount)

Performance Tips
For better accuracy, add more training examples

Include common variations of transaction descriptions

Retrain model periodically with new data

Use consistent naming patterns in transactions

🔮 Future Enhancements
User authentication and data persistence

Advanced visualization with Plotly

REST API for external integrations

Mobile app companion

Receipt image OCR integration

Spending trends and forecasting

Multi-language support

Custom category training

🤝 Contributing
Contributions are welcome! Please feel free to submit pull requests or open issues for:

Bug fixes

New features

Documentation improvements

Performance enhancements

📄 License
This project is open source and available under the MIT License.

🆘 Support
If you encounter any issues:

Check this README for troubleshooting steps

Look at existing GitHub issues

Create a new issue with:

Error messages

Steps to reproduce

Your environment details

🎉 Acknowledgments
Built with Streamlit

Machine learning with scikit-learn

Data handling with pandas

Visualizations with matplotlib

⭐ If you find this project useful, please give it a star!