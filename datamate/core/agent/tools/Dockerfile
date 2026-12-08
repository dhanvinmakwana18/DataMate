FROM python:3.12-slim

ENV HOME=/tmp
ENV MPLCONFIGDIR=/tmp
ENV DATAMATE_SANDBOX=1

RUN pip install --no-cache-dir \
    pandas==2.2.3 \
    numpy==1.26.4 \
    scikit-learn==1.5.2 \
    matplotlib==3.8.4

RUN useradd -m -u 1000 sandbox_user

WORKDIR /workspace
USER sandbox_user
