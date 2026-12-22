# Quantum Elasticity Solver

**[Try the live demo](https://embarrassed-susannah-qudotcom-91e1100c.koyeb.app)**

A bar pulled at one end, solved four ways: with **HHL**, **VQLS** and an **adiabatic** method, and with a classical **LU** solver as the reference. You choose the size, the force and the methods in the browser, then compare how close each one gets and how it converges.

> The three quantum methods are **simulated as linear algebra** with NumPy and SciPy. No circuit is run, so the times shown in the app are those of the simulation and say nothing about quantum speed-up.

## The problem

We solve **Ax = b**, where **A** is the tridiagonal stiffness matrix of a 1D bar, **b** the force and **x** the displacement of each node. For n = 4:

```
A = |  2  -1   0   0 |
    | -1   2  -1   0 |
    |  0  -1   2  -1 |
    |  0   0  -1   1 |
```

Every method is scored with the same cost, `1 − |⟨ψ|A|b⟩|² / ‖Aψ‖²`. It is zero when ψ is the exact solution, up to its length.

## What each method does here

| Method | In this app | Cost at n = 4 |
|---|---|---:|
| **HHL** | Inverts the eigenvalues of A and adds the eigenvectors one at a time: the state HHL would prepare with perfect phase estimation | 4e-16 |
| **VQLS** | Minimizes the cost over a normalized vector with Powell's method | < 1e-15 |
| **Adiabatic** | Evolves the state from \|b⟩ under the Hamiltonian of Subaşı et al., step by step | 2e-2 with 1,000 steps, 4e-3 with 10,000 |
| **Classical** | `scipy.linalg.solve` (LU), the reference | 0 |

VQLS starts from one fixed point, so it can stop in a local minimum. With the default load it finds the solution for every size from 2 to 10 except n = 3 and n = 8.

## Run it

**Docker Compose**

```bash
git clone https://github.com/qudotcom/QLP-SOLVER.git
cd QLP-SOLVER
docker-compose up --build
```

The app is on http://localhost:3000 and the API on http://localhost:8000.

**Without Docker**, in two terminals:

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

```bash
cd frontend
python -m http.server 3000
```

**On Koyeb:** the root `Dockerfile` serves the page and the API from one container, on port 8000.

[![Deploy to Koyeb](https://www.koyeb.com/static/images/deploy/button.svg)](https://app.koyeb.com/deploy?name=qlp-solver&type=git&repository=github.com/qudotcom/QLP-SOLVER&branch=main&builder=dockerfile&instance_type=free&regions=fra&ports=8000;http;/)

## API

| Endpoint | Method | What it returns |
|---|---|---|
| `/solve` | POST | The solution, cost and convergence of each chosen method |
| `/demo` | GET | The same for the default n = 4 problem |
| `/methods` | GET | The available methods |
| `/health` | GET | Health check |

```bash
curl -X POST http://localhost:8000/solve \
  -H "Content-Type: application/json" \
  -d '{"matrix_size": 4, "methods": ["hhl", "vqls", "adiabatic", "classical"], "adiabatic_steps": 1000}'
```

## Files

| Path | Content |
|---|---|
| `backend/main.py` | The four methods and the API |
| `frontend/` | The page (HTML, CSS, JavaScript, Chart.js) |
| `Dockerfile`, `nginx.koyeb.conf`, `supervisord.conf` | Single container for Koyeb |
| `docker-compose.yml` | Local setup with two containers |

## Credits

Group 19, École Centrale Casablanca, January 2026: Abdelouahed Tahri, Adam Amour, Aasmaa Ouamalich and Meriem El Abzaze.

The adiabatic method follows Subaşı, Somma and Orsucci, *Quantum algorithms for systems of linear equations inspired by adiabatic quantum computing* (Physical Review Letters, 2019).

## License

MIT
