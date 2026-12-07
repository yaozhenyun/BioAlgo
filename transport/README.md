# Model request transport

The relay forwards supported model requests and returns streamed responses. The media bridge and cache handle larger visual inputs. Job records and the session guard support recovery when an SSH tunnel disconnects. The controller tracks uncertain upstream completion independently of the transport connection.

The Windows relay uses OpenSSH and listens on loopback. Configure the SSH alias in your own SSH config and select a key with `BIOALGO_RELAY_SSH_KEY`. The remote guard path assumes the repository layout under `/opt/bioalgo`. Credentials must be supplied by the operator. Treat any locally generated request records and tunnel logs as private operational state.

The guard, media and reliability tests are in this directory. The backend package contains the corresponding provider and response-stream adapters.
