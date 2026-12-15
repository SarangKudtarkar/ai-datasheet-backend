-- Requests by outcome (blocked = stopped before any model call)
SELECT status, COUNT(*) AS requests, ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM requests), 1) AS percent
FROM requests GROUP BY status ORDER BY requests DESC;
-- Tokens and latency per role (only requests that reached the model)
SELECT role, COUNT(*) AS requests, ROUND(AVG(prompt_tokens + completion_tokens)) AS avg_tokens,
       ROUND(AVG(latency_ms)) AS avg_ms, MAX(latency_ms) AS max_ms
FROM requests WHERE llm_calls > 0 GROUP BY role;
-- Which tools are used most
SELECT tool, COUNT(*) AS uses FROM request_tools GROUP BY tool ORDER BY uses DESC;
-- Questions that needed approval, and what happened next (same thread)
SELECT a.status AS first_status, COALESCE(b.status, 'no follow-up') AS next_status, COUNT(*) AS threads
FROM requests a LEFT JOIN requests b ON b.thread_id = a.thread_id AND b.id > a.id
WHERE a.status = 'needs_approval' GROUP BY 1, 2;
-- Slowest 5 answered requests
SELECT time, role, latency_ms, llm_calls, prompt_tokens + completion_tokens AS tokens
FROM requests WHERE status = 'answered' ORDER BY latency_ms DESC LIMIT 5;
-- Errors by type
SELECT error, COUNT(*) AS count FROM requests WHERE status = 'error' GROUP BY error;
-- Estimated cost per 1000 answered questions at $0.33 in / $0.71 out per million tokens
SELECT ROUND(1000.0 * AVG(prompt_tokens * 0.33 + completion_tokens * 0.71) / 1e6, 3) AS usd_per_1000
FROM requests WHERE status = 'answered';
