# 🐔 ByteFight Competitive Agent

Adversarial search • decision optimization • competitive evaluation

Turn-based adversarial AI agent built for the ByteFight ladder environment.

---

## Demo

<img src="assets/demo.gif" width="420"/>

Full match video: <a href="assets/demo.mp4">demo.mp4</a>

---

## Performance

**Elo:** 1663  
**Rank:** Top-25 ladder  
**Matches played:** 1,163  
**Benchmark threshold:** ≥90%

<table>
<tr>
<td><img src="assets/ranking.png" width="320"/></td>
<td><img src="assets/stats.png" width="320"/></td>
</tr>
</table>

---

## Bots

The project evolved through multiple agent iterations:

- **Yolanda** — random baseline  
- **Shayla** — greedy agent with hand-tuned weights  
- **Austin** — greedy agent with trained weights  
- **Bryce** — opponent modeling, lookahead, beam search, and search-context caching for faster decision time  

Final ladder performance reflects later-generation agents.

---

## Environment

The agent operates in a constrained competitive setting:

- 8×8 board, two agents  
- Turn-based play (40 turns per agent)  
- Partial observability (trapdoor signals)  
- Global time budget for decision making  
- Limited actions (movement, egg placement, turd placement)  
- Objective: maximize egg production  

Game rules and mechanics are included in this repository for reproducibility.  
See `/docs` for HTML documentation and rules.

---

## Agent

Implements decision logic for:

- movement planning  
- egg placement optimization  
- opponent avoidance  
- hazard handling (trapdoors)  
- time-bounded action selection  

Later iterations incorporate:

- opponent behavior modeling  
- lookahead search  
- beam pruning  
- search-context caching for faster runtime decisions  

---

## Results

- Sustained Elo above baseline agents  
- Reached Top-25 ladder placement  
- Tested across 1k+ competitive matches  
- Exceeded benchmark performance threshold  

All results obtained through ladder gameplay rather than offline simulation.

---

## Run Locally

Clone repository:

```bash
git clone <repo-url>
cd <repo-name>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a local match:

```bash
python3 engine/run_local_agents.py <AgentA> <AgentB>
```

Example:

```bash
python3 engine/run_local_agents.py Yolanda Yolanda
```

---

## Repository Structure

```
assets/         → gameplay demo and performance visuals  
3600-agents/    → agent implementations  
engine/         → game engine for local execution  
docs/           → HTML + API documentation and rules  
requirements.txt
```

Assignment materials are included for reproducibility of the original environment.

---

## Development Context

- Agent designed and tested in a competitive ladder setting  
- Performance evaluated using Elo and match outcomes  
- Iterated via gameplay feedback rather than static evaluation  

---

## Notes

This repository contains:

- the agent  
- the environment  
- documentation  
- match context  

allowing local execution and reproduction of gameplay behavior.
