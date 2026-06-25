# Figure 1 - Closed-Loop Lifecycle

**Authored by:** Bipin Aasi  
**Date:** May 21, 2026

**Use when asked:** "What happens over time?" or "Is retraining time-based or data-based?"

This diagram shows process ownership. It uses color for lanes and shape for type: rectangles are work steps, cylinders are stores, and diamonds are gates.

```mermaid
flowchart TB
    subgraph Online["Online Inference"]
        REQ[Incoming record]
        SCORE[Score active bundle]
        DECIDE[Apply threshold<br/>emit decision]
        PLOG[(Prediction log)]
    end

    subgraph Feedback["Feedback + Maturation"]
        OUTCOME[Downstream outcome<br/>review / consumer signal]
        FB[(Feedback table)]
        JOIN[Join by prediction_id<br/>after maturation window]
        LABEL[Build training label<br/>decision + correctness]
        MATURE[(Mature joined labels)]
    end

    subgraph Training["Offline Training"]
        TRIGGER{Weekly scheduler<br/>trigger passes?}
        SNAP[Create training snapshot]
        TRAIN[Train challenger]
        REG[(Model registry)]
    end

    subgraph Evaluation["Evaluation + Release"]
        REF[(Reference evaluation set)]
        EVAL[Offline champion/challenger<br/>comparison]
        GATE{Promotion gate}
        SHADOW[Shadow live traffic<br/>no user impact]
        APPROVE[Human approval]
        CANARY[Canary rollout]
        POINTER[(Active pointer)]
    end

    REQ --> SCORE --> DECIDE --> PLOG
    DECIDE --> OUTCOME --> FB
    PLOG --> JOIN
    FB --> JOIN --> LABEL --> MATURE
    MATURE --> TRIGGER
    TRIGGER -->|No| SKIP[Record skipped run]
    TRIGGER -->|Yes: enough labels, severe drift, or planned change| SNAP --> TRAIN --> REG
    REG --> EVAL
    POINTER --> EVAL
    MATURE --> EVAL
    REF --> EVAL
    EVAL --> GATE
    GATE -->|Fail| REJECT[Reject challenger<br/>log reason]
    GATE -->|Pass| SHADOW --> APPROVE --> CANARY --> POINTER
    CANARY -->|Guardrail breach| ROLLBACK[Rollback pointer] --> POINTER

    classDef online fill:#e8f3ff,stroke:#2563eb,color:#102a43
    classDef feedback fill:#fff4d6,stroke:#b7791f,color:#3b2f14
    classDef training fill:#e9f8ee,stroke:#2f855a,color:#123524
    classDef release fill:#f3e8ff,stroke:#805ad5,color:#2d1b52
    class REQ,SCORE,DECIDE,PLOG online
    class OUTCOME,FB,JOIN,LABEL,MATURE feedback
    class TRIGGER,SNAP,TRAIN,REG,SKIP training
    class REF,EVAL,GATE,SHADOW,APPROVE,CANARY,POINTER,REJECT,ROLLBACK release
```

**Legend.** Blue = online inference. Yellow = delayed feedback and label maturation. Green = offline training. Purple = evaluation, rollout, and rollback.

**Side note.** The scheduler is time-based, but training execution is data/risk-gated. A weekly run can legitimately record "skipped" if there is not enough mature signal.

**Likely discussion point.** The maturation window exists because the first feedback to arrive is often biased toward easy or high-attention cases. Waiting reduces the risk of training on a misleading early slice.
