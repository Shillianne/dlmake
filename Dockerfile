FROM python:3.12

ARG USERNAME=tester

RUN useradd -m -s /bin/bash $USERNAME

USER $USERNAME
WORKDIR /home/$USERNAME

COPY ./requirements.txt /home/$USERNAME
RUN --mount=type=cache,target=/home/$USERNAME/.cache/pip \
	pip install --no-cache-dir --upgrade -r /home/$USERNAME/requirements.txt

WORKDIR /home/$USERNAME/src

CMD python -m unittest discover tests/ "*_test.py"
