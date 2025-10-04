import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import re
import joblib
import os

class ExpenseCategorizer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=1000, 
            ngram_range=(1, 2),
            stop_words='english'
        )
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.categories = []
        self.is_trained = False
        self.accuracy = 0.0
    
    def create_sample_dataset(self):
        """Create a labeled dataset of transaction samples - FIXED VERSION"""
        # Create lists with EXACTLY the same length
        texts = []
        categories = []
        
        # Food & Dining - 12 items
        food_texts = [
            'swiggy order 250', 'zomato food delivery 180', 'dominos pizza 450',
            'mcdonalds meal 320', 'starbucks coffee 180', 'food court lunch 200',
            'restaurant dinner 600', 'uber eats 350', 'pizza hut 380',
            'cafe coffee 120', 'kfc bucket 550', 'burger king 280'
        ]
        texts.extend(food_texts)
        categories.extend(['Food'] * len(food_texts))
        
        # Travel & Transportation - 12 items
        travel_texts = [
            'uber ride 150', 'ola cab 200', 'rapido bike 80', 'metro recharge 500',
            'bus ticket 50', 'train booking 800', 'flight tickets 4500', 'airport taxi 300',
            'fuel petrol 1000', 'car rental 1200', 'auto rickshaw 60', 'train pass 200'
        ]
        texts.extend(travel_texts)
        categories.extend(['Travel'] * len(travel_texts))
        
        # Shopping - 9 items
        shopping_texts = [
            'amazon purchase 1500', 'flipkart order 2500', 'myntra clothes 1200',
            'big bazaar grocery 800', 'dmart shopping 1500', 'decathlon sports 900',
            'bookstore 450', 'electronics store 5000', 'shopping mall 3000'
        ]
        texts.extend(shopping_texts)
        categories.extend(['Shopping'] * len(shopping_texts))
        
        # Bills & Utilities - 9 items
        bills_texts = [
            'electricity bill 1200', 'mobile recharge 299', 'internet bill 800',
            'water bill 300', 'gas cylinder 900', 'credit card payment 5000',
            'insurance premium 2000', 'netflix subscription 499', 'hotel stay 2500'
        ]
        texts.extend(bills_texts)
        categories.extend(['Bills'] * len(bills_texts))
        
        # Entertainment - 6 items
        entertainment_texts = [
            'movie tickets 600', 'concert tickets 1500', 'amazon prime 149',
            'spotify premium 99', 'bowling alley 400', 'theme park 1200'
        ]
        texts.extend(entertainment_texts)
        categories.extend(['Entertainment'] * len(entertainment_texts))
        
        # Healthcare - 6 items
        healthcare_texts = [
            'medical store 350', 'hospital bill 2000', 'doctor consultation 500',
            'pharmacy 180', 'diagnostic lab 800', 'dental checkup 600'
        ]
        texts.extend(healthcare_texts)
        categories.extend(['Healthcare'] * len(healthcare_texts))
        
        # Verify lengths are equal
        if len(texts) != len(categories):
            raise ValueError(f"Array length mismatch: texts={len(texts)}, categories={len(categories)}")
        
        data = {
            'text': texts,
            'category': categories
        }
        
        return pd.DataFrame(data)
    
    def preprocess_text(self, text):
        """Clean and preprocess transaction text"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = ' '.join(text.split())
        return text
    
    def extract_amount(self, text):
        """Extract numerical amount from transaction text"""
        amounts = re.findall(r'\d+', text)
        return float(amounts[-1]) if amounts else 0.0
    
    def train(self, df=None):
        """Train the TF-IDF + Logistic Regression model"""
        if df is None:
            df = self.create_sample_dataset()
        
        print(f"Dataset shape: {df.shape}")
        print(f"Text samples: {len(df['text'])}")
        print(f"Category samples: {len(df['category'])}")
        
        # Preprocess text
        df['processed_text'] = df['text'].apply(self.preprocess_text)
        
        # Get unique categories
        self.categories = sorted(df['category'].unique())
        print(f"Categories found: {self.categories}")
        
        # Prepare features and labels
        X = df['processed_text']
        y = df['category']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        
        # Transform text to TF-IDF features
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Train model
        self.model.fit(X_train_tfidf, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_tfidf)
        self.accuracy = accuracy_score(y_test, y_pred)
        
        self.is_trained = True
        
        print(f" Model trained successfully!")
        print(f"Accuracy: {self.accuracy:.3f}")
        
        return self.accuracy
    
    def predict(self, transaction_text):
        """Predict category for a transaction text"""
        if not self.is_trained:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Preprocess text
        processed_text = self.preprocess_text(transaction_text)
        
        # Transform to TF-IDF
        text_tfidf = self.vectorizer.transform([processed_text])
        
        # Predict
        prediction = self.model.predict(text_tfidf)[0]
        probabilities = self.model.predict_proba(text_tfidf)[0]
        
        # Get confidence scores for all categories
        confidence_scores = {
            category: prob for category, prob in zip(self.model.classes_, probabilities)
        }
        
        # Extract amount
        amount = self.extract_amount(transaction_text)
        
        return {
            'transaction': transaction_text,
            'category': prediction,
            'confidence': confidence_scores[prediction],
            'amount': amount,
            'all_probabilities': confidence_scores
        }
    
    def predict_batch(self, transaction_list):
        """Predict categories for multiple transactions"""
        results = []
        for transaction in transaction_list:
            try:
                result = self.predict(transaction)
                results.append(result)
            except Exception as e:
                results.append({
                    'transaction': transaction,
                    'category': 'Unknown',
                    'confidence': 0.0,
                    'amount': 0.0,
                    'error': str(e)
                })
        return results
    
    def save_model(self, filepath='models/expense_model.pkl'):
        """Save the trained model and vectorizer"""
        if not self.is_trained:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'vectorizer': self.vectorizer,
            'model': self.model,
            'categories': self.categories,
            'accuracy': self.accuracy
        }
        joblib.dump(model_data, filepath)
        print(f" Model saved to {filepath}")
    
    def load_model(self, filepath='models/expense_model.pkl'):
        """Load a trained model and vectorizer"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        self.vectorizer = model_data['vectorizer']
        self.model = model_data['model']
        self.categories = model_data['categories']
        self.accuracy = model_data['accuracy']
        self.is_trained = True
        print(f" Model loaded from {filepath}")

def test_model():
    """Simple test function"""
    print(" Testing Expense Categorizer...")
    
    categorizer = ExpenseCategorizer()
    
    try:
        accuracy = categorizer.train()
        print(f"Training successful! Accuracy: {accuracy}")
        
        # Test a prediction
        test_text = "swiggy 250"
        result = categorizer.predict(test_text)
        print(f"Prediction test: {test_text} -> {result['category']} (confidence: {result['confidence']:.3f})")
        
        return categorizer
        
    except Exception as e:
        print(f" Error: {e}")
        return None

if __name__ == "__main__":
    test_model()