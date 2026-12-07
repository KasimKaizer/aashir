# Package API

- Re-export supported names from the [agent facade](../../src/aashir/agent/__init__.py) or [tools facade](../../src/aashir/tools/__init__.py) and list them in that facade's `__all__`.
- Re-export types that appear in public signatures or in the type of an exported value from the same facade.
- Import through the corresponding facade in examples and tests of public behavior.
- Prefix module-level implementation-only helpers, classes, and constants with `_`. Internal modules and focused unit tests may import these names directly. That import does not make them public.
- Keep CLI entry points and framework hooks under the names their callers require. They are entry points, not general package API.
- Give Pydantic models used in provider-visible JSON Schema unprefixed class names and add a one-line comment explaining that the name determines provider-visible `$defs` and `$ref` keys. Include a schema model in `__all__` only when the export rule above applies. Test the generated schema when renaming one.

## External integrations

- Obtain user consent, check the remote endpoint and permissions, and agree on a supported protocol version before enabling an external integration. Define the integration's policy before enabling it. Claim support only for versions that have been agreed and tested.
