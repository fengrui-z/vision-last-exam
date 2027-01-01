FROM python:3.11-slim

RUN pip install --no-cache-dir numpy pillow scipy opencv-python-headless

WORKDIR /workspace
COPY assets/coral_chiral/ /workspace/coral_chiral/
RUN for i in 1 2 3 4 5 6 7 8; do for side in a b; do test -s "/workspace/coral_chiral/pair_${i}_${side}.png" || exit 1; done; done

CMD ["sleep", "infinity"]
