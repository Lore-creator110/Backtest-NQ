# Forward test su GitHub Actions - passi per metterlo in funzione

Una volta fatto, lo script 61 gira ogni mattina sui server di GitHub (07:40 e 08:40 italiane),
con il PC acceso o spento, e salva i risultati nel repo. Il report piu' recente si legge
nella pagina principale del repo (README), anche dal telefono.

File gia' pronti nella cartella del progetto:
- .github/workflows/forward_test.yml   l'attivita' pianificata di GitHub
- requirements_forward.txt             le librerie Python da installare
- .gitignore                           esclude dal repo i dati pesanti (2 GB), i video e la API key

## 1. Pubblica la cartella come repo privato (GitHub Desktop, il modo piu' semplice)
1. Installa GitHub Desktop (desktop.github.com) e accedi con il tuo account.
2. File > Add local repository > scegli C:\Users\loren\OneDrive\Desktop\Backtest-NQ.
   Dira' che non e' ancora un repository: clicca "create a repository" e conferma.
3. A sinistra vedrai i file da salvare (script, data/forward, i file forward_*, il workflow).
   Controlla che NON compaia databento_key.txt. Scrivi un messaggio tipo "primo commit" e
   premi "Commit to main".
4. In alto premi "Publish repository": lascia spuntato "Keep this code private" e conferma.

(Alternativa da riga di comando, se hai git: nella cartella del progetto
 git init && git add -A && git commit -m "primo commit"
 poi crea il repo privato su github.com e segui i comandi "push an existing repository".)

## 2. Metti la API key Databento nel repo come secret
Su github.com, nel repo: Settings > Secrets and variables > Actions > New repository secret.
Name: DATABENTO_API_KEY   Secret: il contenuto di databento_key.txt (una riga).

## 3. Prima esecuzione a mano
Nel repo: scheda Actions > "Forward test NQ" > Run workflow.
Nel campo opzioni puoi scrivere --tutte per smaltire in una volta tutto l'arretrato
(7 sessioni + quelle nel frattempo, circa 0,6 $ l'una); senza opzioni fa 5 sessioni a run.
Dopo 2-3 minuti il run diventa verde e il README mostra il report aggiornato.
Se diventa rosso, GitHub ti manda una email: il motivo e' nel passo "Esegui il forward test".

## 4. Spegni la vecchia attivita' sul PC
Utilita' di pianificazione di Windows: disabilita l'attivita' delle 23:15 (run_forward.bat),
altrimenti PC e GitHub scrivono due registri diversi. Per vedere i risultati anche nella
cartella del PC basta premere "Fetch origin" / "Pull" in GitHub Desktop.

## Note
- GitHub puo' far partire l'orario pianificato con qualche minuto di ritardo nelle ore di punta;
  per questo ci sono due orari. Se nessuna sessione e' nuova il run finisce in un minuto e
  non spende nulla.
- GitHub disattiva le pianificazioni dei repo fermi da 60 giorni senza commit: qui c'e' un commit
  ogni giorno di borsa, quindi non succede.
- La sessione del giorno D viene elaborata la mattina di D+1 (Databento la rende disponibile
  circa 8 ore dopo la chiusura, come succedeva gia' con l'orario delle 23:15).
