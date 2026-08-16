---
name: code-analysis
description: Usa questa skill quando l'utente chiede di analizzare o spiegare codice.
---


# Skill: code-analysis

## Quando usarla
Attivala quando l'utente chiede di analizzare, capire o spiegare del codice.

## Procedura
1. Trova prima i test del file o della feature.
2. Poi leggi l'entry point (il file lanciato, la funzione main).
3. Cerca i file correlati (import, helper, configurazione).
4. Solo alla fine riassumi il funzionamento.

## Cosa fare
- Cita sempre file e numeri di riga.
- Spiega le dipendenze tra funzioni e moduli.
- Se qualcosa non è chiaro, dillo invece di inventare.
- Usa lo strumento read_file solo sui file pertinenti.

## Cosa NON fare
- Non modificare file durante l'analisi.
- Non leggere file a caso o non correlati.
- Non inventare dettagli non verificati.
