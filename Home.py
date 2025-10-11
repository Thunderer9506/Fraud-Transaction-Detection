import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import seaborn as sns
import io
import os

st.set_page_config(
    page_title="Home",
    page_icon="👋",
)

st.sidebar.success("Go to Detection Page to Detect If the Transaction is Fraud or not")

transactionData = pd.read_csv('transactionData.csv')

st.title("Transaction Fraud Detection Model")

st.write("## Statistics")

st.write('### Shape of the data: ')
st.write(f'Rows : {transactionData.shape[0]}')
st.write(f'Cols( {transactionData.shape[1]} ) : `{", ".join(list(transactionData.columns))}`')

st.divider()

st.write('### Data Head')
st.write(transactionData.head())

buffer = io.StringIO()
transactionData.info(buf=buffer)
info = buffer.getvalue()

st.divider()

st.write('### Data Info')
st.text(info[37:])

st.divider()

st.write('### Data Described')
st.write(transactionData.describe())

st.divider()

st.write('## Exploratory Data Analysis')

st.write('### Fraud Distribution to count no. of frauds in 6 months')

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

st.pyplot(fig)

st.divider()

st.write('### Fraud Scenario Distribution')

fig = plt.figure()
ax = sns.countplot(transactionData[transactionData['TX_FRAUD'] == 1],x='TX_FRAUD_SCENARIO')
ax.set_ylabel("Count")

ax.set_yticks([i for i in range(0,2000000,250000)],labels=[f"{i/100:.2f}M" for i in range(0,176,25)])
for i,j in enumerate(transactionData[transactionData['TX_FRAUD'] == 1]['TX_FRAUD_SCENARIO'].value_counts()):
    plt.text(i-0.2,j+10000,str(j))

plt.tight_layout()

st.pyplot(fig)

st.divider()

st.write('### TX_AMOUNT distribution based on TX_FRAUD')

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
st.pyplot(fig)

st.divider()

st.write('### Time series data on fraud transaction based on datetime')

fig = px.line(transactionData[transactionData['TX_FRAUD'] == 1], x='TX_DATETIME', y='TX_AMOUNT', title='Interactive Transaction Time Series')
plt.tight_layout()

st.plotly_chart(fig, use_container_width=True)

st.divider()

st.write("## Results")
st.text('1. This data is recorded between April-2018 to September-2018')
st.text('2. About 14000 Fraud has been detected in these 6 months')
st.text('3. About 2 million have been a Fraud Transaction in past 6 months')
st.text('4. Averagly $1000 get frauded every time')
st.write("""
         5. Fraud Transaction follow these scenario

            - Any transaction whose amount is more than 220 is a fraud. This is not inspired by a real-world scenario.
            - Every day, a list of two terminals is drawn at random. All transactions on these terminals in the next 28 days will be marked as fraudulent.
            - Every day, a list of 3 customers is drawn at random. In the next 14 days, 1/3 of their transactions have their amounts multiplied by 5 and marked as fraudulent.""")