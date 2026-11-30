# choke

A trust layer that sits between any application and its LLMs. It checks every answer against its sources,
retries the right way when a check fails, abstains when it cannot verify, and attaches a certificate to
what it lets through. Built on this repository's research: failures are decided by the problem, so retries
are correlated and a verifier's pass gets less trustworthy with every retry (retry inflation).

## Users

- Developers who ship RAG bots, agents or reasoning loops and need a hallucination number they can defend.
  They integrate with one line (an OpenAI-compatible base URL) or the Python `Guard`.
- Reviewers, examiners and decision makers watching a live demo on a projector: they must understand in
  seconds what was checked, what was rejected, and why the final answer can be trusted.

## Surfaces

- Console (operate): a playground that runs one question through the layer live, a traffic view of
  requests that went through the proxy, and an integrate page with copyable snippets.

## Voice

Plain, exact, unhyped. Numbers come with what they were measured on. "Can't verify" is a feature, said
without apology.

## Assumptions (inferred from the brief, not confirmed by the owner)

- Light, paper-like default because the main live use is a projector demo and daytime desk work; a dark
  theme follows the system setting.
- English UI; the owner writes Hinglish in chat but the product targets an international developer audience.
