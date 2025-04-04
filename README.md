# A2 Coursework

This README contains instructions on how to setup and run the A2 coursework project.

## Installation

Build the Docker image from the root of the repository:

```bash
docker build -t a2 .
```

Start the Docker container and expose port 8888 to access the notebooks for modules 1,2, and 3:

```bash
docker run -d -p 8888:8888 -v ${PWD}:/a2 a2
```

- Access localhost:8888 on a web browser for the Jupyter server containing the notebooks.

**Note:** For module 3 the raw NIfTI data is not contained in the git repository as it is too large but the extracted subvolumes are available. The source of the raw lung tumor CT scans can be found at https://www.cancerimagingarchive.net/collection/lidc-idri/.

## Autogeneration Tools Declaration

ChatGPT was used to assist in the development of this project in the following ways:

1. Generation of all Google-style docstrings.
2. The layout of subplots in figures and the method of overlaying the PET on the CT scan.
