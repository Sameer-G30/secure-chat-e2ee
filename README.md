# 🔒 Secure Chat

Secure Chat is a real-time 1:1 messenger. The server stores and relays ciphertext. Each browser holds its own identity key, decrypts the conversation locally, and then classifies that plaintext for scam and phishing language. Scores stay on the device.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB" alt="React" />
  <img src="https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite" />
  <img src="https://img.shields.io/badge/ONNX-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX" />
</p>

![Conversation](./assets/Conversation.png)

## Table of Contents

- [Architecture](#architecture)
- [Features](#features)
- [Technologies Used](#technologies-used)
- [Prerequisites](#prerequisites)
- [Installation and Setup](#installation-and-setup)
- [How to Run](#how-to-run)
- [Visual Overview](#visual-overview)
- [Future Enhancements](#future-enhancements)
- [Contributing](#contributing)

## Architecture

The sender encrypts before the network. FastAPI authenticates the user, stores the public key, and relays `{ciphertext, nonce, key_epoch}`. The recipient checks the Poly1305 tag, decrypts, and only then runs the ONNX classifier.

Postgres holds accounts, refresh-token hashes, conversation membership, the public epoch counter, ciphertext envelopes, and the address book. It has no column for plaintext or for a private key.

Typing, presence, message timing, and the epoch counter are metadata the server can see. Epoch rotation changes the subkey used for later messages. A stolen long-term session key can still derive earlier epochs.

```mermaid
flowchart LR
  subgraph senderDevice [Sender device]
    plainOut["Plaintext"]
    encrypt["XChaCha20-Poly1305"]
  end
  subgraph server [FastAPI and Postgres]
    relay["Store ciphertext, nonce, and epoch"]
  end
  subgraph recipientDevice [Recipient device]
    decrypt["Decrypt and verify"]
    onnx["ONNX scam classifier"]
    render["Show the message"]
  end
  plainOut --> encrypt --> relay --> decrypt --> onnx --> render
```

A click-through of the trust boundary is in [`docs/01-demo-script.md`](docs/01-demo-script.md).

## Features

- **Accounts:** Registration and login with Argon2id, rate limits, 15-minute access tokens, and refresh tokens that rotate on every use. Reuse of an already-rotated refresh token revokes that account's other refresh tokens. Login returns the same error for an unknown username and a wrong password.
- **Identity keys:** The browser generates an X25519 keypair. The server receives the public half. The private half is sealed in IndexedDB with Argon2id. This browser stays signed in across a reload until Logout, which deletes that session record.
- **Encrypted 1:1 chat:** XChaCha20-Poly1305 with associated data bound to the conversation, the sender, and the epoch. History loads as ciphertext and is decrypted in the tab. Contacts live in Postgres.
- **Epoch counter:** The server increments a public integer after 50 persisted messages or 24 hours, then broadcasts the new value. Clients encrypt the next send with that integer and still open older envelopes with the epoch stored on each one.
- **WebSocket auth:** The browser asks for a one-time ticket over an authenticated HTTP call, then connects with that ticket. A socket closed because the access token expired refreshes once and reconnects.
- **Scam warning:** After a message verifies, ONNX Runtime Web scores it in a worker. The default graph is the distilled MiniLM student (`distilbert_student`). If that export is missing, the app falls back to `distilbert_default`. Settings can switch one account to `distilbert_best`. One graph is loaded at a time. The banner is a warning. It does not hide or delete the message.
- **Chat extras:** Profile photo, device-side image checks, clear-chat-for-me, and forward by sealing a new envelope for the destination conversation.

## Technologies Used

- **Frontend:** React, Vite, TypeScript, libsodium, ONNX Runtime Web
- **Backend:** FastAPI, PostgreSQL, Alembic, PyJWT, Argon2id
- **On-device model:** DistilBERT distilled to a MiniLM student, exported to ONNX int8
- **Development:** uv, Docker Compose, pytest, Vitest

## Prerequisites

- Docker, with Compose
- Node.js 22
- Python 3.11.9 and [uv](https://docs.astral.sh/uv/) if you run tests or export a model outside the API container

## Installation and Setup

```bash
git clone https://github.com/Sameer-G30/secure-chat-e2ee.git
cd secure-chat-e2ee
cp .env.example .env
```

In `.env`, replace `POSTGRES_PASSWORD` and `JWT_SECRET_KEY`. Keep `DATABASE_URL` on the same password. `JWT_SECRET_KEY` should be at least 32 random bytes (`openssl rand -hex 32`).

`FRONTEND_ORIGIN` must be the exact origin in the address bar. The default is `http://localhost:5173`.

The scam banner reads an ONNX export from `frontend/public/ml/`. Those files are not in the git clone. Messaging still runs without them. Export details are in `ml/scripts/export_student.py`.

## How to Run

From the repository root:

```bash
docker compose up --build
```

Wait until [http://localhost:8000/health](http://localhost:8000/health) succeeds. The API container applies Alembic migrations before it binds. Postgres stays on the Compose network and is not published on the host.

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Register two users in two browser profiles. Each profile creates its identity key on first login. Add each other as contacts and send a message. The network payload is ciphertext, nonce, and epoch.

For a quicker epoch bump during a demo, set `EPOCH_ROTATE_AFTER_MESSAGES=2` in `.env` and recreate the API container.

### Tests

Backend, from `backend/` (in-memory SQLite; Docker is not required):

```bash
uv sync
uv run pytest
```

Frontend, from `frontend/`:

```bash
npm test
```

## Visual Overview

### Login
![Login](./assets/Login.png)

### Conversation
![Conversation](./assets/Conversation.png)

### Scam warning
![Scam warning](./assets/Scam_Warning.png)

### Settings
![Settings](./assets/Settings.png)

## Future Enhancements

- **Hosted deployment:** TLS, a public API host, and a static frontend. Local Compose is the current path.
- **Safety numbers:** Out-of-band verification so a public key is not trusted on first use alone.
- **Multi-device recovery:** Sync or recover the identity key. A new browser today cannot decrypt history for an account that already has a public key.
- **Forward secrecy:** A ratchet so a stolen long-term key cannot derive every epoch.
- **Horizontal scaling:** Move WebSocket tickets and fan-out off process memory and onto a shared broker.

## Contributing

Contributions are welcome! Please fork the repository and submit a pull request.
