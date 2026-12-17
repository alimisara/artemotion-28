# Experimental design

The analysis used 1,572 training paintings and 86 development paintings. Each subtask used a different prediction unit.

| Study | Unit | Validation |
|:--|:--|:--|
| [ST1](st1/) | One caption and one of eight emotion labels | Three folds by painting |
| [ST2](st2/) | The positive vote share for a hidden language group | Three folds with four simulated reveal masks |
| [ST3](st3/) | A positive vote share for each image and target language | Four folds with nested calibration |

The shared modules define [data preparation](data.py), [metrics](metrics.py) and [submission validation](submission.py). The [baseline experiments](official_baselines.py) follow the organizers’ methods.

Earlier studies examined [multilingual sentiment estimation](st2_multilingual/) and [Swahili as a hidden target](st2_analysis/). The [development comparison](../docs/development-results.md) covers all scored languages.
