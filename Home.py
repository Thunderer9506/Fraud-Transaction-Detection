import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import seaborn as sns
import io

# Page Configuration
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide"  # Makes better use of screen space
)

# Sidebar
with st.sidebar:
    st.title("Navigation")
    st.success("Go to Detection Page to Detect If the Transaction is Fraud or not")


transactionData = pd.read_csv('transactionData.csv')

@st.cache_resource
def fraudDistribution():
    fig = plt.figure(dpi=120)
    plt.bar(x=[0,1],height=[1739474,14681])
    plt.yticks([i for i in range(0,2000001,200000)],
            labels=[f"{i/10}M" for i in range(0,22,2)])
    plt.xticks([0,1],labels=["Real_TX","Fraud_TX"])
    plt.xlabel("Fraud",fontdict={'size':12,'weight':300})
    plt.ylabel("Count",fontdict={'size':12,'weight':300})
    plt.title("TX_Fraud Distribution",fontdict={'size':16,'weight':600})
    for i,j in enumerate(transactionData['TX_FRAUD'].value_counts()):
        plt.text(i-0.1,j+10000,str(j))
    plt.tight_layout()
    return fig

@st.cache_resource
def fraudScenario():
    fig = plt.figure(dpi=120)
    ax = sns.countplot(transactionData[transactionData['TX_FRAUD'] == 1],x='TX_FRAUD_SCENARIO')
    ax.set_ylabel("Count")
    plt.title("TX_FRAUD_SCENARIO Distribution",fontdict={'size':16,'weight':600})
    ax.set_yticks([i for i in range(0,2000000,250000)],labels=[f"{i/100:.2f}M" for i in range(0,176,25)])
    for i,j in enumerate(transactionData[transactionData['TX_FRAUD'] == 1]['TX_FRAUD_SCENARIO'].value_counts()):
        plt.text(i-0.2,j+10000,str(j))

    plt.tight_layout()
    return fig

@st.cache_resource
def TX_AMOUNT_distribution():
    fig = plt.figure(dpi=120)
    plt.bar(x=[0,1],height=[92153692.32,1925677.76])
    plt.yticks([i for i in range(0,100000000,10000000)],
            labels=[f"{i*10}M" for i in range(0,10)])
    plt.xticks([0,1],labels=["Real_TX","Fraud_TX"])
    plt.xlabel("Fraud",fontdict={'size':12,'weight':300})
    plt.ylabel("Price",fontdict={'size':12,'weight':300})
    plt.title("TX_Fraud vs Price Distribution",fontdict={'size':16,'weight':600})

    plt.text(-0.2,93153692.32,"92,153,692.32")
    plt.text(0.85,2925677.76,"1,925,677.76")

    plt.tight_layout()
    return fig

@st.cache_resource
def timeSeries():
    fig = px.line(transactionData[transactionData['TX_FRAUD'] == 1], x='TX_DATETIME', y='TX_AMOUNT', title='Interactive Transaction Time Series')
    plt.tight_layout()
    return fig

@st.cache_resource
def featureCorrelation():
    corrData = transactionData.drop(['TX_DATETIME'],axis=1)
    fig = plt.figure()
    corr = corrData.corr()
    sns.heatmap(corr)
    return fig

# Main Content
st.title("🔍 Transaction Fraud Detection Dashboard")
st.markdown("""
    This dashboard provides comprehensive insights into transaction fraud patterns 
    from April 2018 to September 2018.
""")

# Key Metrics in columns
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Transactions", f"{transactionData.shape[0]:,}")
with col2:
    st.metric("Fraud Transactions", f"{len(transactionData[transactionData['TX_FRAUD'] == 1]):,}")
with col3:
    st.metric("Total Fraud Amount", f"${transactionData[transactionData['TX_FRAUD'] == 1]['TX_AMOUNT'].sum():,.2f}")
with col4:
    fraud_rate = (len(transactionData[transactionData['TX_FRAUD'] == 1]) / len(transactionData)) * 100
    st.metric("Fraud Rate", f"{fraud_rate:.2f}%")

# Data Overview (Collapsible)
with st.expander("📊 Data Overview", expanded=False):
    st.write('### Dataset Information')
    st.write('#### Data Sample')
    st.dataframe(transactionData.head(), width='stretch')

    st.write('#### Data Statistics')
    st.dataframe(transactionData.describe(), width='stretch')

# Visualizations in Tabs
tab1, tab2, tab3, tab4 = st.tabs(["Fraud Distribution", "Amount Analysis", "Time Series Analysis", "Correlation"])

with tab1:
    st.write("### Fraud Transaction Distribution")
    col1, col2 = st.columns(2)
    with col1:
        # Your existing fraud distribution bar chart
        st.pyplot(fraudDistribution())
    with col2:
        # Your existing fraud scenario distribution
        st.pyplot(fraudScenario())
    #  Key Findings
    st.markdown("## 🎯 Key Findings")
    st.markdown("""
    * **Volume**: Approximately 14,000 fraud cases detected over 6 months
    * **Financial Impact**: Nearly $2 million in fraudulent transactions
    * **Average Fraud**: Approximately $1,000 per fraudulent transaction
    * **Patterns**: 
        * Transactions over $220 are flagged as potential fraud
        * Daily random terminal monitoring system
        * Customer transaction pattern analysis
    """)

with tab2:
    st.write("### Transaction Amount Analysis")
    # Your existing amount distribution chart
    st.pyplot(TX_AMOUNT_distribution())

with tab3:
    st.write("### Temporal Fraud Patterns")
    # Your existing time series plot
    st.plotly_chart(timeSeries(), width='stretch')

with tab4:
    st.write('### Feature Correlation')

    st.pyplot(featureCorrelation())


# Footer
st.divider()
st.markdown("""
    <div style='text-align: center'>
        <small>Developed for Fraud Detection Analysis | Data Period: April 2018 - September 2018</small>
    </div>
""", unsafe_allow_html=True)
