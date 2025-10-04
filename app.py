import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

# Set page config FIRST
st.set_page_config(
    page_title="Smart Expense Categorizer",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .success-box {
        padding: 1rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Try to import the model with better error handling
try:
    sys.path.append('.')  # Add current directory to path
    from expense_model import ExpenseCategorizer
    import_success = True
except ImportError as e:
    st.error(f"❌ Import Error: {e}")
    st.info("""
    **Troubleshooting steps:**
    1. Make sure `expense_model.py` is in the same directory as `app.py`
    2. Check that `expense_model.py` contains the `ExpenseCategorizer` class
    3. Verify there are no syntax errors in `expense_model.py`
    """)
    import_success = False

def main():
    # Main header
    st.markdown('<h1 class="main-header">💰 Smart Expense Categorizer</h1>', unsafe_allow_html=True)
    st.markdown("### Automatically categorize your transactions using Machine Learning!")
    
    if not import_success:
        st.stop()
    
    # Initialize session state
    if 'categorizer' not in st.session_state:
        st.session_state.categorizer = ExpenseCategorizer()
        st.session_state.model_trained = False
        st.session_state.predictions = []
    
    # Sidebar
    with st.sidebar:
        st.title("⚙️ Controls")
        st.markdown("---")
        
        # Model training section
        st.subheader("Model Training")
        
        if not st.session_state.model_trained:
            if st.button("🚀 Train Model", type="primary", use_container_width=True):
                with st.spinner("Training machine learning model..."):
                    try:
                        accuracy = st.session_state.categorizer.train()
                        st.session_state.model_trained = True
                        st.success(f"✅ Model trained successfully!")
                        st.info(f"**Accuracy:** {accuracy:.3f}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Training failed: {str(e)}")
            st.info("Click the button above to train the model first.")
        else:
            st.success("✅ Model is trained and ready!")
            if hasattr(st.session_state.categorizer, 'accuracy'):
                st.metric("Model Accuracy", f"{st.session_state.categorizer.accuracy:.3f}")
            
            if st.button("🔄 Retrain Model", use_container_width=True):
                with st.spinner("Retraining model..."):
                    try:
                        accuracy = st.session_state.categorizer.train()
                        st.success(f"✅ Model retrained! Accuracy: {accuracy:.3f}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ Retraining failed: {str(e)}")
        
        st.markdown("---")
        
        # Quick test section
        st.subheader("Quick Tests")
        if st.session_state.model_trained:
            test_cases = ["swiggy 250", "uber 300", "amazon 1500", "movie 500"]
            for test_case in test_cases:
                if st.button(f"Test: {test_case}", key=f"test_{test_case}"):
                    try:
                        result = st.session_state.categorizer.predict(test_case)
                        st.success(f"**{result['category']}** ({(result['confidence']*100):.1f}% confident)")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
        else:
            st.info("Train the model to enable quick tests")
        
        st.markdown("---")
        
        # Data management
        st.subheader("Data Management")
        if st.button("🗑️ Clear All Predictions", use_container_width=True):
            st.session_state.predictions = []
            st.success("Predictions cleared!")
            st.rerun()
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📥 Input Transactions")
        
        if not st.session_state.model_trained:
            st.warning("⚠️ Please train the model first using the sidebar!")
        else:
            # Input method selection
            input_method = st.radio(
                "Choose input method:",
                ["Single Transaction", "Multiple Transactions"],
                horizontal=True
            )
            
            if input_method == "Single Transaction":
                transaction = st.text_input(
                    "Enter transaction description:",
                    placeholder="e.g., swiggy 250, uber ride 300, amazon purchase 1500",
                    key="single_input"
                )
                
                if st.button("🎯 Categorize Transaction", type="primary", use_container_width=True) and transaction:
                    with st.spinner("Analyzing transaction..."):
                        try:
                            result = st.session_state.categorizer.predict(transaction)
                            st.session_state.predictions.append(result)
                            
                            # Display result
                            st.success("✅ Transaction categorized!")
                            
                            # Create a nice result display
                            confidence_color = "🟢" if result['confidence'] > 0.7 else "🟡" if result['confidence'] > 0.5 else "🔴"
                            
                            st.markdown(f"""
                            **📋 Transaction:** {result['transaction']}  
                            **🏷️ Category:** **{result['category']}**  
                            **🎯 Confidence:** {confidence_color} {result['confidence']:.3f}  
                            **💰 Amount:** ₹{result['amount']}
                            """)
                            
                        except Exception as e:
                            st.error(f"❌ Error categorizing transaction: {str(e)}")
            
            else:  # Multiple Transactions
                transactions_text = st.text_area(
                    "Enter multiple transactions (one per line):",
                    height=150,
                    placeholder="swiggy 250\nuber 300\namazon 1500\nelectricity bill 1200\nmovie tickets 500",
                    key="batch_input"
                )
                
                if st.button("🎯 Categorize All", type="primary", use_container_width=True) and transactions_text:
                    transactions = [tx.strip() for tx in transactions_text.split('\n') if tx.strip()]
                    
                    if transactions:
                        with st.spinner(f"Categorizing {len(transactions)} transactions..."):
                            try:
                                results = st.session_state.categorizer.predict_batch(transactions)
                                st.session_state.predictions.extend(results)
                                st.success(f"✅ Successfully categorized {len(transactions)} transactions!")
                            except Exception as e:
                                st.error(f"❌ Error in batch processing: {str(e)}")
    
    with col2:
        st.header("📊 Results & Analysis")
        
        if not st.session_state.model_trained:
            st.info("👆 Train the model and categorize some transactions to see results here!")
        
        elif st.session_state.predictions:
            # Convert predictions to DataFrame
            df = pd.DataFrame(st.session_state.predictions)
            
            # Display summary stats
            st.subheader("📈 Summary")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                total_amount = df['amount'].sum()
                st.metric("Total Amount", f"₹{total_amount:,.2f}")
            
            with col2:
                avg_confidence = df['confidence'].mean()
                st.metric("Avg Confidence", f"{avg_confidence:.3f}")
            
            with col3:
                total_transactions = len(df)
                st.metric("Total Transactions", total_transactions)
            
            # Display transactions table
            st.subheader("📋 Categorized Transactions")
            display_df = df[['transaction', 'category', 'confidence', 'amount']].copy()
            display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.3f}")
            display_df['amount'] = display_df['amount'].apply(lambda x: f"₹{x}")
            st.dataframe(display_df, use_container_width=True)
            
            # Visualizations
            st.subheader("📊 Category Distribution")
            
            if len(df) > 0:
                # Category count chart
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
                
                # Plot 1: Transaction count by category
                category_counts = df['category'].value_counts()
                ax1.bar(category_counts.index, category_counts.values, color='skyblue')
                ax1.set_title('Number of Transactions by Category')
                ax1.set_ylabel('Count')
                ax1.tick_params(axis='x', rotation=45)
                
                # Plot 2: Total amount by category
                amount_by_category = df.groupby('category')['amount'].sum()
                ax2.bar(amount_by_category.index, amount_by_category.values, color='lightgreen')
                ax2.set_title('Total Amount by Category (₹)')
                ax2.set_ylabel('Amount (₹)')
                ax2.tick_params(axis='x', rotation=45)
                
                plt.tight_layout()
                st.pyplot(fig)
            
            # Export option
            st.subheader("💾 Export Data")
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download as CSV",
                data=csv,
                file_name="categorized_expenses.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        else:
            st.info("📝 No transactions categorized yet. Enter some transactions in the left panel!")
    
    # Footer
    st.markdown("---")
    st.markdown("Developed by [Ipsita ROY]( http://localhost:8501)")
    st.markdown("© 2024 Smart Expense Categorizer - All rights reserved.")

if __name__ == "__main__":
    main()