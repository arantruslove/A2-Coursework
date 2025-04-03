FROM python:3.11-slim

# Copying project files to the image
WORKDIR /a2
COPY requirements.txt .

# Installing requirements
RUN pip install -r requirements.txt

# Start the Jupyter notebooks on port 8888
WORKDIR /a2
CMD ["jupyter", "notebook", "--port=8888", "--no-browser", "--ip=0.0.0.0", \
    "--allow-root", "--NotebookApp.token=''", "--notebook-dir=/a2/notebooks"]