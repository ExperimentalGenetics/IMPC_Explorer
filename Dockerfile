FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY streamlit/ ./streamlit/
COPY config.yaml .

EXPOSE 8501

#CMD ["streamlit", "run", "streamlit/app.py", \
#     "--server.address=0.0.0.0", "--server.port=8501", \
#     "--server.headless=true"]

ENTRYPOINT ["streamlit", "run"]
CMD ["streamlit/app.py", "--server.port", "8501", "--server.baseUrlPath", "/impc-metabolic-explorer"]
