## ADDED Requirements

### Requirement: Continuous rolling preview
The G1 client SHALL preserve the model session across consecutive preview blocks and identify its cursor as virtual.

#### Scenario: A continuous observation stream
- **WHEN** the client requests a new block within the previous plan window
- **THEN** the server returns the next ten Rail20 targets under the same episode, using one warm refinement after the initial four evaluations

#### Scenario: A session is interrupted
- **WHEN** inference stops or a request fails validation
- **THEN** a late response cannot install a plan in the next session

### Requirement: Timely asynchronous actions
The ordinary asynchronous client SHALL publish raw and fitted actions together and discard candidates with fewer than two usable fitted samples.

#### Scenario: A reply arrives after the last usable transition
- **WHEN** the final sample is the only remaining point or the whole prediction has expired
- **THEN** no command from this candidate is installed and the next observation can be processed

### Requirement: Training-compatible camera geometry
G1 rolling preview transport SHALL preserve the server's letterbox geometry and color channel order.

#### Scenario: A camera produces a non-square color frame
- **WHEN** the client sends the frame to the model
- **THEN** the decoded RGB input equals the server's 224 by 224 bilinear letterbox reference pixel for pixel
