# Frozen opening-suite balance audit

Scores are from White's perspective. Fixed budget: 5,000,000 nodes/position, 1 thread(s), 512 MiB hash.

Suite SHA-256: `98fa0393298e8a2d03a7567ffd69e9182b81faf0c62d54fa0895c515b3fa28b0`

| ID | Opening | Eval (cp) | Flag | Depth | SelDepth | PV |
|---|---|---:|---:|---:|---:|---|
| O01 | Ruy Lopez: Closed | +42 | OK | 27 | 48 | Re1 b5 |
| O02 | Ruy Lopez: Berlin | +23 | OK | 30 | 45 | Bxc6 dxc6 dxe5 Nf5 Qxd8+ Kxd8 Rd1+ Ke8 Nc3 Be7 |
| O03 | Italian: Giuoco Pianissimo | +30 | OK | 30 | 45 | c3 |
| O04 | Italian: Evans Gambit | -24 | OK | 24 | 43 | d4 d6 |
| O05 | Scotch Game | +18 | OK | 28 | 38 | Nc3 d5 |
| O06 | Four Knights: Spanish | +26 | OK | 27 | 40 | d3 |
| O07 | Petrov Defense | +37 | OK | 26 | 48 | Bd3 Bd6 |
| O08 | Vienna Game | -69 | OK | 25 | 44 | bxc3 |
| O09 | King's Gambit | -89 | >80cp | 26 | 57 | d4 |
| O10 | Philidor Defense | +64 | OK | 27 | 52 | Bf4 O-O Qd2 Nc6 O-O-O Nxd4 Qxd4 a6 e5 dxe5 |
| O11 | Sicilian: Najdorf | +41 | OK | 25 | 52 | Be3 |
| O12 | Sicilian: Dragon | +64 | OK | 27 | 49 | Be3 Nc6 f3 Bg7 Qd2 O-O O-O-O d5 exd5 Nxd5 |
| O13 | Sicilian: Classical | +57 | OK | 26 | 51 | Bg5 |
| O14 | Sicilian: Sveshnikov | +35 | OK | 28 | 50 | Ndb5 d6 Nd5 Nxd5 exd5 Nb8 a4 Be7 Be2 O-O |
| O15 | Sicilian: Accelerated Dragon | +43 | OK | 25 | 45 | Be3 Nf6 Bc4 O-O Bb3 d5 exd5 Na5 Qd2 Nxb3 |
| O16 | Sicilian: Kan | +48 | OK | 24 | 41 | Qe2 d6 f4 Nd7 Nc3 b5 a3 Nc5 g4 Ne7 |
| O17 | Sicilian: Taimanov | +40 | OK | 25 | 42 | Be3 a6 |
| O18 | Sicilian: Alapin | +12 | OK | 27 | 42 | cxd4 d6 |
| O19 | Sicilian: Closed | +2 | OK | 29 | 40 | Nge2 e6 Be3 Nd4 Bd2 Ne7 Nxd4 cxd4 Ne2 O-O |
| O20 | French: Classical | +49 | OK | 25 | 49 | Nf3 Nc6 |
| O21 | French: Winawer | +74 | OK | 26 | 45 | bxc3 |
| O22 | French: Tarrasch | +55 | OK | 29 | 38 | c3 |
| O23 | Caro-Kann: Classical | +34 | OK | 28 | 45 | Nf3 Nd7 |
| O24 | Caro-Kann: Advance | +56 | OK | 24 | 38 | Be3 |
| O25 | Pirc Defense | +72 | OK | 25 | 54 | Bd3 Nc6 h3 Nb4 Be2 c5 d5 e6 a3 Na6 |
| O26 | Modern Defense | +77 | OK | 25 | 58 | Bd3 Nd7 |
| O27 | Scandinavian Defense | +90 | >80cp | 28 | 49 | Bc4 |
| O28 | Alekhine Defense | +56 | OK | 24 | 39 | Be2 Bf5 |
| O29 | Queen's Gambit Declined | +20 | OK | 29 | 47 | Nf3 h6 |
| O30 | Queen's Gambit Accepted | +28 | OK | 27 | 48 | O-O a6 Nbd2 cxd4 Nxd4 Bc5 b3 Bxd4 exd4 O-O |
| O31 | Slav Defense | +44 | OK | 26 | 49 | Ne5 Nbd7 Nxc4 Nb6 Ne5 a5 h4 h6 f3 Bh7 |
| O32 | Semi-Slav Defense | +26 | OK | 28 | 51 | Qc2 Bd6 Bd3 O-O O-O e5 cxd5 cxd5 e4 dxe4 |
| O33 | Nimzo-Indian Defense | +18 | OK | 26 | 34 | Nf3 b6 |
| O34 | King's Indian Defense | +67 | OK | 25 | 42 | Be2 |
| O35 | Gruenfeld Defense | +35 | OK | 27 | 42 | bxc3 |
| O36 | Queen's Indian Defense | +35 | OK | 25 | 39 | O-O |
| O37 | Catalan Opening | +26 | OK | 29 | 49 | O-O dxc4 Qc2 a6 a4 Bd7 Qxc4 Bc6 Bf4 Bd6 |
| O38 | English: Symmetrical | +13 | OK | 28 | 40 | d4 cxd4 |
| O39 | English: Reversed Sicilian | +21 | OK | 28 | 42 | Nf3 |
| O40 | Reti Opening | +12 | OK | 26 | 40 | Nbd2 |

- `|eval| > 80 cp` or mate: **2/40**
- `|eval| > 120 cp` or mate: **0/40**
- Mate scores: **0/40**
