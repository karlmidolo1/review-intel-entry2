# Session 4: monitored batch
This add-on leaves the supplied model and scoring code unchanged. The batch job writes its normal artifacts, inserts all predictions in a single PostgreSQL transaction, then atomically publishes last-successful-job gauges. An independent exporter stays up between weekly jobs so Prometheus can scrape it. Grafana displays the latest successful batch, not a live online inference API. A failed batch must not be presented as a fresh success; inspect the job exit status and last-success timestamp. Scoring throughput excludes model loading and database writes; job throughput includes process startup, scoring, plots and database persistence, but excludes container startup. No review text is written to the audit table. The additional psycopg dependency is pinned in Dockerfile.monitor, separate from the training requirements.

From the project directory, create .env from env.example using a random alphanumeric password and ensure .env is gitignored. Then:

```sh
docker compose build batch
docker compose up -d db exporter prometheus grafana
docker compose run --rm batch
docker compose exec -T db psql -U review -d review -c 'SELECT run_id, model_version, count(*) FROM predictions GROUP BY run_id, model_version;'
curl -fsS http://localhost:8001/metrics
```

Open http://localhost:3000/d/review-entry1/ (anonymous viewer). The dashboard may take several seconds after the job for Prometheus to scrape. To stop the stack without deleting the database, use `docker compose down` (no `-v`).
