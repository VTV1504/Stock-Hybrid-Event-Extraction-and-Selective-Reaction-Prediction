# Event deduplication audit

Status: PARTIAL. Implementation and candidate counts are verified; semantic adjudication and causal performance impact are unresolved. No rows were deleted and no policy was chosen using outcomes.

## Actual stages

The listing crawler tracks seen article URLs. The cached export contains 1,596 unique URLs and no identical `raw_text` rows. The rule parser deduplicates within a call using ticker, event type, ex-right date, record date, payment date and event description. Since it is invoked separately per article, this is not cross-article semantic matching. That key also omits financial terms as separate fields, so it is not a complete economic-identity model.

The frozen modeling runner does not drop repeated ticker/date/type rows. Earlier audit reports grouped these rows diagnostically; grouping was not a deduplication operation. Event IDs are row identifiers, not proof of economically distinct actions.

## Verified candidate counts

| Population and criterion | Rows considered | Members in repeated groups | Groups | Excess if one kept |
| --- | ---: | ---: | ---: | ---: |
| Cached articles, exact URL | 1,596 | 0 | 0 | 0 |
| Cached articles, literal raw text | 1,596 | 0 | 0 | 0 |
| Recovered event, identical exported fields except ID | 7,035 | 0 | 0 | 0 |
| Recovered event, nonmissing ticker/ex-right date/type | 3,154 | 2,284 | 747 | 1,537 |
| Modeling rows, ticker/adjusted date/type | 2,470 | 1,961 | 517 | 1,444 |

Of the 517 modeling groups, 171 involve more than one source URL and 346 occur within one source URL; the largest group has 29 rows. The coarse grouping would reduce 2,470 rows to 1,026 representatives if applied mechanically, but that is only an accounting counterfactual, not an approved deduplicated dataset. Missing-date records are excluded from the recovered-event coarse grouping to avoid declaring every undated ticker/type pair a duplicate.

## Interpretation

An identical text or identical exported row is a literal duplicate. Shared ticker/date/type with repeated terms and sources is a candidate semantic duplicate that requires checking original evidence. Different tranches, entitlement periods, rights terms, payment dates or simultaneous cash/stock components may be distinct events. Neither shared labels nor similar returns establish event identity, and they were not used in this audit.

Candidate groups and member financial fields are exported to `audit/candidate_duplicate_groups.csv` and `audit/candidate_duplicate_members.csv`. These files support human review, not automatic deletion. Concentration can overweight some actions and reduce the effective independent sample size. Ticker-clustered CIs address part of within-ticker dependence, but do not establish semantic uniqueness or eliminate common-date market dependence.

No model was retrained on a deduplicated cohort because no validated action identity is available. A later rule must be defined from source/term evidence before inspecting performance; the same identity policy must apply to all partitions. Any evaluation on the already accessed final period must be labeled exploratory, with retained counts, overlap across splits and composition reported. A new locked period is needed for independent confirmation.
