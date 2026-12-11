# 🧠 Build a NCM RAG Chatbot with LangChain, PGVector, and LLMs

This guide will help you build a **Retrieval-Augmented Generation (RAG)** chatbot using:

- 🧱 **LangChain**: a framework to connect LLMs with data  
- 🗃️ **PGVector**: a vector database inside PostgreSQL  
- 🧠 **LLMs**: like OpenAI, LLama, or you can find many open source or open weights models 👉 **[https://huggingface.co/models](https://huggingface.co/models)**
- 📡 Real-world weather alert data from the **National Center for Meteorology (NCM)**

---

## 📖 Basic Terminology

| Term        | Explanation |
|-------------|-------------|
| **RAG**     | *Retrieval-Augmented Generation*: combines LLMs with your custom data. Instead of answering from memory, the LLM retrieves relevant information from your documents. |
| **LangChain** | A Python library that helps you chain together LLMs, embeddings, vector stores, and prompts into one smart system. |
| **Embedding** | A numerical representation of text (vector). Similar texts have similar embeddings. |
| **Vector DB / PGVector** | A special type of database that stores embeddings and finds similar ones quickly. PGVector is a PostgreSQL extension for this. |
| **Retriever** | The component that searches the vector DB for relevant info. |
| **LLM (Large Language Model)** | A powerful language model like OpenAI’s GPT or LLama that can generate answers and summaries. |

---

## 🌦️ Weather Data Source (from NCM)

We'll use real weather alerts from the **Saudi National Center for Meteorology (NCM)**:

👉 [https://meteo.ncm.gov.sa/public/ews/latest.json](https://meteo.ncm.gov.sa/public/ews/latest.json)

### Example Usage

You should fetch this JSON data and preprocess it into a format suitable for embedding, such as plain text. Here's an example snippet to get started:

```python
import requests

def fetch_ncm_warnings():
    url = "https://meteo.ncm.gov.sa/public/ews/latest.json"
    response = requests.get(url)
    data = response.json()
    
    documents = []

    for alert in data:
        alert_text = f"""
            ⚠️ العنوان: {alert.get('title')}
            📍 المنطقة: {alert.get('regionAR')}
            🗓️ من: {alert.get('fromDate')} إلى: {alert.get('toDate')}
            🚨 نوع الإنذار: {alert.get('alertTypeAr')}
            💨 الحالة الجوية: {alert.get('alertStatusAr')}
            🔹 المخاطر:
            """
        for hazard in alert.get('alertHazards', []):
            alert_text += f"  - {hazard.get('descriptionAr')}\n"

        alert_text += "\n🗺️ المحافظات:\n"
        for gov in alert.get('governorates', []):
            alert_text += f"  - {gov.get('nameAr')} (خط العرض: {gov.get('latitude')}, خط الطول: {gov.get('longitude')})\n"

        alert_text += "\n📢 الإجراء: " + ", ".join([
            action.get('descriptionAr') for action in alert.get('alertActions', [])
        ])

        documents.append(alert_text.strip())
    
    return documents
```



