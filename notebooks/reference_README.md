Here is the complete project in plain language, from the original idea to where you are now.

# 1. The project in one sentence

You are building a **maritime chokepoint early-warning system** that monitors shipping traffic and external security conditions to identify when an important shipping passage may be moving toward disruption.

The important word is **early-warning**.

The system is not trying to say:

> “A disruption will definitely happen tomorrow.”

It is trying to say:

> “Conditions around this chokepoint are becoming unusual enough that the risk deserves attention.”

---

# 2. Why this project exists

A huge amount of world trade passes through a small number of narrow maritime passages.

Examples include:

* Suez Canal
* Panama Canal
* Strait of Hormuz
* Bab el-Mandeb
* Malacca Strait
* Taiwan Strait
* Gibraltar Strait
* Cape of Good Hope

If one of these locations experiences disruption, ships may have to:

* wait;
* reduce transit;
* reroute;
* sail longer distances;
* change schedules;
* change vessel deployment.

This can affect global supply chains.

So the main research question is:

$$
\boxed{
\text{Can we detect signs of disruption before or as it begins?}
}
$$

---

# 3. The 8 chokepoints

Your system currently monitors these eight locations:

| # | Chokepoint           | Importance                           |
| - | -------------------- | ------------------------------------ |
| 1 | Suez Canal           | Europe–Asia route                    |
| 2 | Bab el-Mandeb Strait | Entrance to Red Sea/Suez route       |
| 3 | Strait of Hormuz     | Major oil and tanker route           |
| 4 | Panama Canal         | Atlantic–Pacific shortcut            |
| 5 | Malacca Strait       | Major Asian trade route              |
| 6 | Taiwan Strait        | Major East Asian shipping corridor   |
| 7 | Gibraltar Strait     | Mediterranean–Atlantic gateway       |
| 8 | Cape of Good Hope    | Major alternative/rerouting corridor |

So geographically, the system is intentionally diverse.

---

# 4. The basic idea

Think of normal shipping as having a pattern.

For example, maybe Hormuz normally sees roughly a certain amount of tanker traffic every Tuesday in June.

Your model learns:

$$
\text{What should normal traffic look like today?}
$$

Then it observes:

$$
\text{What actually happened today?}
$$

The difference is:

$$
\boxed{
Residual =
Actual -
Expected
}
$$

If actual traffic behaves very differently from expected traffic, that becomes evidence of stress.

---

# 5. The original traffic-only system

Your first version used only shipping behaviour.

It can be summarized as:

```text
Historical traffic
        ↓
Expected-normal forecasting
        ↓
Compare expected vs actual
        ↓
Detect anomalies
        ↓
Check persistence/state change
        ↓
Traffic stress score
        ↓
Warning
```

---

# 6. What traffic information you monitor

You do not only look at the number of vessels.

You use two broad dimensions:

### Vessel count

How many ships are moving through the chokepoint?

### Capacity

How much shipping capacity is represented by those vessels?

That distinction matters.

Imagine:

```text
Yesterday:
100 ships

Today:
100 ships
```

At first glance traffic looks identical.

But perhaps yesterday those ships represented:

```text
5 million units of capacity
```

and today:

```text
3 million
```

Something significant may still have changed.

---

# 7. You also separate vessel fleets

The project currently maintains separate channels for:

* total traffic;
* container vessels;
* tankers;
* dry-bulk vessels.

So rather than building one mysterious score from everything, you can ask:

> Is the whole chokepoint abnormal?

or:

> Is something unusual specifically happening to tankers?

This is particularly valuable for Hormuz because tanker behaviour may change earlier than total traffic.

---

# 8. Layer 1 — XGBoost expected-normal model

The first model is XGBoost.

Its job is **not directly to predict disruptions**.

Its job is:

$$
\boxed{
\text{Predict normal traffic}
}
$$

It learns from things such as earlier traffic:

$$
t-1
$$

$$
t-2
$$

$$
t-3
$$

$$
t-7
$$

$$
t-14
$$

$$
t-28
$$

plus rolling historical statistics and calendar patterns.

Conceptually:

$$
\hat{Y}_t
=
f(
Y_{t-1},
Y_{t-7},
Y_{t-14},
seasonality,
historical\ behaviour
)
$$

where:

$$
\hat{Y}_t
$$

is expected traffic.

---

# 9. Why predict normal traffic instead of disruption directly?

Because verified maritime disruptions are rare.

You have thousands of normal daily traffic observations but only a small number of major verified disruptions.

Training something like:

```text
Disruption = 1
Normal = 0
```

directly would therefore be statistically weak and highly imbalanced.

Instead, your system learns normal behaviour from a much larger dataset.

Then unusual behaviour becomes the signal.

That's an important design choice.

---

# 10. Traffic anomaly

Once the model predicts normal traffic:

$$
Residual_t
=
Actual_t-Predicted_t
$$

Suppose:

$$
Expected=100
$$

and:

$$
Actual=96.
$$

Probably normal.

But suppose:

$$
Expected=100
$$

and:

$$
Actual=48.
$$

That is potentially important.

However, a residual of `-52` may be unusual at one chokepoint and less unusual at another.

So you normalize the residual against its **own historical distribution**.

---

# 11. Causal normalization

Your model estimates what past residuals normally look like using only historical observations.

Conceptually:

$$
z_t=
\frac{
Residual_t-\text{historical median}
}{
\text{historical robust scale}
}
$$

Crucially:

$$
\boxed{\text{only dates before }t}
$$

are used to normalize observation \(t\).

That prevents future information from leaking into today's signal.

---

# 12. Layer 2 — Kalman filtering

XGBoost answers:

> Is today's observed traffic different from expected traffic?

But one unusual day might just be random noise.

So you also use a Kalman-filter/state-space layer.

Its job is to ask:

> Is the underlying traffic state itself changing?

For example:

```text
Monday       slightly low
Tuesday      lower
Wednesday    lower
Thursday     much lower
Friday       lower
```

That persistent pattern is much more interesting than:

```text
Monday       normal
Tuesday      very low
Wednesday    normal
Thursday     normal
Friday       normal
```

The Kalman layer helps distinguish temporary noise from developing state change.

---

# 13. Multiple views of the same traffic behaviour

Your traffic score combines several forms of evidence.

In simple language:

### Anomaly magnitude

How unusual is today?

### Agreement

Do different traffic measurements tell the same story?

### Short-term persistence

Has the abnormality continued for several days?

### Longer persistence

Is it becoming sustained?

### State shift

Does the underlying traffic regime appear to be changing?

So you are not simply asking:

$$
\text{Is today weird?}
$$

You are closer to asking:

$$
\boxed{
\text{Is traffic unusually different AND persistent AND changing state?}
}
$$

---

# 14. Traffic stress score

Those components produce a channel score between approximately:

$$
0\rightarrow1.
$$

Examples:

```text
system_score
container_score
tanker_score
dry_bulk_score
```

Important:

$$
\boxed{
0.8\neq80\%\ probability
}
$$

These are anomaly/stress indices.

They are **not calibrated disruption probabilities**.

---

# 15. Why separate the channels?

Imagine Hormuz:

```text
Total traffic       normal-ish
Container traffic   normal
Dry bulk            normal
Tankers             highly abnormal
```

If you average everything together, the tanker signal might disappear.

Instead your architecture preserves:

```text
SYSTEM
CONTAINER
TANKER
DRY BULK
```

independently.

This makes the model much easier to explain.

---

# 16. Thresholds

A score alone does not tell you when to raise an alert.

For example:

```text
system_score = 0.41
```

Could be normal for one port and unusual for another.

So each port/channel has its own historical threshold.

Instead of saying:

$$
score>0.8
$$

for every location, you ask:

> How extreme is this score compared with this port's own history?

---

# 17. Thresholds are causal

For each date \(t\):

$$
Threshold_t
$$

is calculated only from observations occurring before \(t\).

So:

```text
July 12 threshold
```

cannot depend on:

```text
July 13
July 14
July 15
```

etc.

Again, this protects the evaluation from future leakage.

---

# 18. False-alert budgets

One of the clever parts of the project is that thresholds aren't selected only to maximize event detection.

They also have an operational constraint.

Your original target was approximately:

$$
\le5\%
$$

alert days during normal periods and approximately:

$$
\le0.45
$$

false-alert episodes per port-month.

The idea is:

> A warning system that alerts constantly is useless.

So the model tries to balance:

$$
Detection
$$

against:

$$
Alert\ burden.
$$

---

# 19. Weekly threshold recalibration

Originally you recalculated every causal threshold every single day.

That was computationally very expensive.

We changed the export pipeline so the threshold is recalibrated approximately every:

$$
7\ days.
$$

So:

```text
Day 1 → calculate threshold
Day 2 → reuse
...
Day 7 → reuse
Day 8 → recalibrate
```

This remains causal.

It is also operationally realistic because alert policies do not necessarily need to be completely redesigned every 24 hours.

---

# 20. Traffic warning hierarchy

You currently have three important traffic warning levels.

### SYSTEM_WARNING_CAUSAL

Aggregate chokepoint traffic is abnormal.

### MAJOR_FLEET_WATCH_CAUSAL

At least one major fleet is abnormal.

### CONFIRMED_MULTICHANNEL_CAUSAL

System-level stress and fleet-level stress are both present.

Conceptually:

```text
Fleet watch
    ↓
More sensitive

System warning
    ↓
Aggregate evidence

Confirmed multichannel
    ↓
More convincing / more selective
```

---

# 21. What the original traffic model was good at

Your traffic model performs best when the disruption develops gradually enough to change shipping behaviour.

Examples:

### Drought/capacity restrictions

Ships start adjusting before complete disruption.

### Security escalation

Shipping companies may pause or alter routes.

### Rerouting

Traffic falls in one chokepoint and changes elsewhere.

### Congestion/operational stress

Patterns evolve over several days.

So the model is particularly useful for:

$$
\boxed{
\text{emerging disruptions}
}
$$

---

# 22. Where traffic alone struggles

Suppose a ship suddenly grounds in a canal.

Before the accident:

```text
Day -7 normal
Day -6 normal
Day -5 normal
Day -4 normal
Day -3 normal
Day -2 normal
Day -1 normal
Day 0 grounding
```

There is nothing unusual for your traffic model to learn from before Day 0.

Examples include events such as:

* sudden grounding;
* collision;
* one-off mechanical failure.

This is an **information limitation**, not necessarily an ML limitation.

No amount of extra XGBoost complexity can create information that was not present in traffic beforehand.

---

# 23. This changed the direction of the project

You realized the traffic system mainly sees:

$$
\boxed{\text{symptoms}}
$$

of disruption.

But if you want earlier warning, you also need information about:

$$
\boxed{\text{causes}}
$$

For example:

```text
Military escalation
        ↓
Security pressure rises
        ↓
Shipping companies react
        ↓
Traffic changes
        ↓
Disruption
```

Traffic only observes the later part.

So we added an external-risk layer.

---

# 24. New architecture

The project is evolving toward:

```text
                  ┌─────────────────────┐
                  │ Historical Traffic  │
                  └──────────┬──────────┘
                             ↓
                  ┌─────────────────────┐
                  │ XGBoost Expected    │
                  │ Normal Traffic      │
                  └──────────┬──────────┘
                             ↓
                  ┌─────────────────────┐
                  │ Traffic Residuals   │
                  └──────────┬──────────┘
                             ↓
                  ┌─────────────────────┐
                  │ Kalman / Persistence│
                  └──────────┬──────────┘
                             ↓
                      TRAFFIC STRESS


External Data
     ↓
┌───────────────┐
│ ACLED Security│
└───────┬───────┘
        ↓
 distance weighting
        ↓
 temporal decay
        ↓
 security normalization
        ↓
  SECURITY RISK


TRAFFIC STRESS + SECURITY RISK
              ↓
       Combined Warning State
```

Later:

```text
Security
Environmental
Operational
```

will form the broader external layer.

---

# 25. External Layer 1 — ACLED security data

This is what you have just built.

You collected ACLED aggregated data for:

* Middle East;
* Africa;
* Asia-Pacific;
* Latin America & Caribbean.

Together these cover all eight chokepoints.

---

# 26. Scale of your ACLED dataset

After restricting the regional data to your modelling period, you processed approximately:

$$
\boxed{597,736}
$$

unique aggregated ACLED rows.

Then you geographically mapped relevant observations to the chokepoints.

Approximately:

$$
\boxed{58,465}
$$

aggregate security observations fell within the defined chokepoint neighbourhoods.

Coverage included roughly:

| Chokepoint        | Nearby ACLED rows |
| ----------------- | ----------------: |
| Suez              |            21,141 |
| Bab el-Mandeb     |            19,790 |
| Panama            |             4,221 |
| Malacca           |             3,887 |
| Taiwan            |             3,199 |
| Gibraltar         |             3,188 |
| Hormuz            |             2,132 |
| Cape of Good Hope |               907 |

---

# 27. Important ACLED limitation

Your ACLED file contains **weekly aggregated events**.

It does not necessarily give the exact latitude/longitude of every single incident.

Instead it provides a geographic centroid for an aggregated group.

Therefore your security layer should be described as:

$$
\boxed{
\text{regional security-pressure model}
}
$$

rather than an exact vessel-attack detector.

---

# 28. ACLED severity

Not every event should contribute equally.

You therefore construct severity from things such as:

* number of events;
* event type;
* sub-event type;
* fatalities.

Conceptually:

$$
Severity=
\log(1+Events)
\times
EventWeight
\times
SubEventWeight
\times
FatalityAdjustment
$$

You use the logarithm so a huge event count doesn't completely overwhelm everything else.

---

# 29. Distance weighting

An attack 30 km from Hormuz should matter much more than conflict 450 km away.

So you calculate Haversine distance between the ACLED centroid and each chokepoint.

You currently retain observations approximately within:

$$
500\ km.
$$

Then apply:

$$
w_{space}
=
e^{-distance/150}.
$$

Meaning:

```text
close event → high contribution
far event → low contribution
```

This is much better than simply saying:

> Every event in Iran affects Hormuz equally.

---

# 30. Temporal decay

Security information also becomes less relevant as it gets older.

A missile attack yesterday should contribute more than one two months ago.

So the model uses approximately a:

$$
14\text{-day half-life}.
$$

Conceptually:

$$
Pressure_t
=
Pressure_{t-1}2^{-1/14}
+
NewSecurityImpulse_t.
$$

If nothing new happens, the security pressure gradually fades.

---

# 31. Security anomaly normalization

Raw security pressure differs greatly across regions.

For example, a region with frequent conflict may naturally have a higher baseline than a quiet location.

So you compare each chokepoint's security pressure against its own past.

This produces:

```text
security_z
```

and:

```text
security_risk_score
```

Again:

$$
\boxed{
security\_risk\_score
\neq
probability
}
$$

It is a normalized security-pressure index.

---

# 32. Current merged dataset

You successfully merged the traffic and security systems using:

```text
date + portname
```

Your current joined dataset contains:

$$
\boxed{19,080}
$$

unique port-day rows covering:

$$
2020\text{-}01\text{-}01
\rightarrow
2026\text{-}07\text{-}12
$$

across:

$$
8
$$

chokepoints.

And you confirmed:

```text
Unique port-date = True
```

which is important because it means each real day/port occurs only once.

---

# 33. Combined warning states

You deliberately did **not** immediately calculate:

$$
0.5Traffic+0.5Security.
$$

That would introduce arbitrary weighting and reduce interpretability.

Instead, you maintain two dimensions:

$$
TrafficStress
$$

and:

$$
SecurityRisk.
$$

This produces four states.

---

# 34. NORMAL

```text
Traffic low
Security low
```

Interpretation:

> Nothing unusual is being observed by either system.

---

# 35. TRAFFIC_ANOMALY

```text
Traffic high
Security low
```

Interpretation:

> Shipping is behaving unusually, but the ACLED security layer does not currently provide an obvious security explanation.

Possible causes could include:

* congestion;
* environmental restrictions;
* maintenance;
* commercial changes;
* data anomalies;
* non-security disruptions.

---

# 36. EXTERNAL_PRECURSOR

This is probably the most scientifically interesting new state.

```text
Traffic normal
Security high
```

Interpretation:

> Security conditions are becoming unusual, but ships have not yet visibly changed behaviour.

This may represent genuine pre-disruption information.

Conceptually:

$$
\boxed{
External\ cause
\rightarrow
before
\rightarrow
Traffic\ symptom
}
$$

This is exactly what your traffic-only model could not detect.

---

# 37. COMPOUND_WARNING

```text
Traffic high
Security high
```

Interpretation:

> Both shipping behaviour and external security conditions are unusual.

This is potentially your highest-confidence security-related warning state.

---

# 38. Current combined-state results

After fixing the integration bug, your current continuous timeline produced approximately:

| State              |   Days |  Share |
| ------------------ | -----: | -----: |
| NORMAL             | 17,626 | 92.38% |
| TRAFFIC_ANOMALY    |    734 |  3.85% |
| EXTERNAL_PRECURSOR |    659 |  3.45% |
| COMPOUND_WARNING   |     61 |  0.32% |

This looks much more sensible than a system constantly firing.

Approximately:

$$
92\%
$$

of port-days remain normal.

Compound warnings are rare:

$$
0.32\%.
$$

But these numbers are currently descriptive rather than final performance statistics.

---

# 39. Why the security threshold is not final

Currently:

$$
SecurityRisk\ge0.80
$$

defines a security warning.

But `0.80` is still provisional.

You have **not yet optimized it using your verified events**, and that is actually good.

If we changed the threshold until the known events looked great, we would overfit.

Instead, the better approach is to calibrate security thresholds based primarily on normal-period alert burden.

---

# 40. Verified disruption catalogue

You already have:

```text
portwatch_disruption_events.csv
```

This is one of the most important pieces of the project.

It includes fields such as:

```text
event_group
event_name
portname
onset_date
end_date
verified
event_type
cause_category
severity
predictability_class
```

This is better than simply having:

```text
Disruption = 1
```

because you can distinguish different physical mechanisms.

---

# 41. Example disruption types

Your catalogue contains cases such as:

### Ever Given

```text
marine casualty / grounding
sudden_exogenous
```

### Taiwan military exercises

```text
security / military
planned_or_announced_security
```

### Panama drought

```text
drought / low water
emerging_environmental
```

### Red Sea crisis

```text
armed attacks / geopolitical conflict
emerging_security_disruption
```

### Hormuz escalation

```text
geopolitical / military escalation
rapid_geopolitical_escalation
```

This lets you ask a better research question.

Not:

> Can my model predict every disruption?

But:

$$
\boxed{
\text{Which types of disruption are predictable from which signals?}
}
$$

---

# 42. Why this classification is important

Consider two events.

### Ever Given

A ship suddenly grounds.

There may be essentially no useful seven-day traffic precursor.

### Panama drought

Water shortages develop over weeks or months.

Transit capacity restrictions emerge gradually.

These are fundamentally different forecasting problems.

Treating them as identical labels would be scientifically misleading.

---

# 43. Current validation question

You are now at the stage where you're testing:

$$
TrafficWarning
$$

versus:

$$
SecurityWarning
$$

before each verified disruption.

For every event onset:

$$
t_0
$$

you examine:

$$
t_0-7
\rightarrow
t_0-1.
$$

---

# 44. Traffic lead time

If the first traffic warning occurred five days before the event:

$$
L_T=5.
$$

---

# 45. Security lead time

If ACLED security pressure crossed its threshold seven days before onset:

$$
L_S=7.
$$

---

# 46. Additional security lead

Then:

$$
\Delta L=L_S-L_T.
$$

For the example:

$$
7-5=2.
$$

So:

$$
\boxed{
ACLED added two days of warning
}
$$

---

# 47. How to interpret \(\Delta L\)

### If:

$$
\Delta L>0
$$

Security warned earlier.

Very interesting.

### If:

$$
\Delta L=0
$$

Both warned at the same time.

### If:

$$
\Delta L<0
$$

Traffic warned earlier.

### If only security fires

That becomes:

```text
EXTERNAL PRECURSOR ONLY
```

and could be especially valuable.

---

# 48. What success would look like

The ideal sequence for something like Hormuz would be:

```text
Security environment starts deteriorating
             ↓
ACLED risk rises
             ↓
EXTERNAL_PRECURSOR
             ↓
Shipping companies react
             ↓
Traffic anomaly appears
             ↓
COMPOUND_WARNING
             ↓
Verified disruption onset
```

In mathematical form:

$$
\boxed{
t_{security}
<
t_{traffic}
<
t_{event}
}
$$

That would be powerful evidence that the external layer adds genuine early-warning information.

---

# 49. What failure can also teach you

Suppose Ever Given gives:

```text
Security = no warning
Traffic = no warning
```

before grounding.

That isn't necessarily embarrassing.

It can support the conclusion:

> Sudden mechanical incidents without observable precursors are not forecastable using the available information set.

That's a scientifically meaningful result.

---

# 50. Environmental layer

Security is only one external cause.

The next planned external component is environmental risk.

This is especially important for Panama.

Possible variables include:

* precipitation;
* 30-day rainfall;
* 90-day rainfall;
* water-level anomalies;
* drought conditions;
* storm proximity;
* wind;
* tropical cyclone activity.

You already identified sources such as NASA POWER and NOAA IBTrACS.

---

# 51. Panama example

A possible sequence is:

```text
Rainfall deficit
       ↓
Lake levels decline
       ↓
Canal authority reduces draft/transit capacity
       ↓
Ship scheduling changes
       ↓
Traffic stress
```

So environmental data may provide warning much earlier than traffic.

---

# 52. Operational layer

The third planned external component is direct operational information.

Examples:

* transit-slot reductions;
* draft restrictions;
* canal notices;
* port closure announcements;
* navigation advisories;
* UKMTO alerts;
* maritime authority warnings.

This layer is potentially extremely powerful because it can represent a direct operational precursor.

---

# 53. Publication-time causality

Operational notices create another important issue.

Suppose a restriction starts June 20.

The notice was published June 10.

The model can legitimately use that information from:

$$
June\ 10
$$

onwards.

But it cannot use it on June 5.

So your external pipeline should eventually track:

```text
event_date
published_at
available_from
```

where possible.

This prevents another form of information leakage.

---

# 54. Final planned architecture

Eventually the complete system becomes:

```text
                    PORTWATCH
                        │
        ┌───────────────┴───────────────┐
        │                               │
        ↓                               ↓
 TRAFFIC LAYER                    EXTERNAL LAYER
        │                               │
        │                    ┌──────────┼─────────┐
        │                    ↓          ↓         ↓
        │                SECURITY   ENVIRONMENT OPERATIONAL
        │                    │          │         │
        ↓                    └──────────┼─────────┘
 Traffic Stress                         ↓
        │                         External Risk
        └───────────────┬───────────────┘
                        ↓
               Combined Risk State
                        ↓
        ┌───────────────┼──────────────────┐
        ↓               ↓                  ↓
     NORMAL       EARLY PRECURSOR      COMPOUND
                                           ↓
                                    High attention
```

---

# 55. Why you are not using another complicated AI model

This is deliberate.

The main problem isn't that XGBoost is too simple.

The main problem was:

$$
\boxed{\text{missing information}}
$$

A neural network cannot predict an external geopolitical shock if it never sees geopolitical information.

So instead of adding more model complexity, you add better information.

That is a much stronger research decision.

---

# 56. Why you are not training on ten events

With only a small verified event catalogue, it would be easy to produce impressive-looking but meaningless results.

For example, you could optimize:

```text
threshold
weights
horizon
model parameters
```

until the ten historical events looked perfect.

That would be overfitting.

Instead your architecture is largely based on:

* causal historical baselines;
* interpretable fixed components;
* false-alert constraints;
* independent event validation.

That is more defensible.

---

# 57. Data leakage control

This is one of the most important methodological themes throughout your project.

You want:

$$
\boxed{
\text{Everything used on date }t
\text{ to have been knowable by }t
}
$$

Examples of what you correctly avoid:

* future traffic values;
* centered rolling averages;
* random train/test splitting;
* future residuals in today's normalization;
* using tomorrow's threshold information.

---

# 58. One issue we fixed

Originally, your event-fold calibration excluded `Target7==1`.

But `Target7` means:

> A disruption will occur during the next seven days.

Using that when calibrating a real-time threshold can leak knowledge of the future event.

So for the continuous traffic export, you changed to:

$$
\boxed{
\text{only historical active/recovery exclusions}
}
$$

rather than future `Target7`.

That makes the continuous warning series more defensible.

---

# 59. Continuous validation matters

Your earlier validator focused heavily on windows around known events.

That is useful for sensitivity.

But it isn't enough for false alarms.

A real warning system runs:

```text
every day
at every port
whether an event happens or not
```

Your current merged table now gives you exactly that:

$$
19,080
$$

unique port-days.

This allows proper continuous false-alert analysis.

---

# 60. The three performance dimensions you should report

Do not summarize the project with one “accuracy” number.

Use three dimensions.

### Detection

$$
DetectionRate
=
\frac{events\ warned}
{events}
$$

### Lead time

$$
LeadTime
=
EventOnset-FirstWarning
$$

### False-alert burden

How often does the model alert when no verified disruption is underway?

Those are much more appropriate for an early-warning system.

---

# 61. You should avoid saying “accuracy”

For example:

> “The model has 100% accuracy.”

would be misleading.

Why?

Because you do not have a standard balanced classification dataset.

Better language is:

> “The system detected X of Y verified event-port cases within the seven-day pre-onset window.”

That is precise.

---

# 62. Current research hypothesis

Your project is gradually testing something like:

$$
\boxed{
\text{Traffic signals are strongest for emerging operational consequences, while external risk signals can provide earlier information about the causes of security/environmental disruptions.}
}
$$

That's a strong research question.

---

# 63. Expected performance by event type

Conceptually:

| Event type          | Traffic       | Security   | Environmental | Operational |
| ------------------- | ------------- | ---------- | ------------- | ----------- |
| Grounding           | Weak          | Weak       | Weak          | Weak        |
| Military escalation | Medium        | **Strong** | Weak          | Medium      |
| Red Sea attacks     | Medium        | **Strong** | Weak          | Medium      |
| Drought restriction | Medium/Strong | Weak       | **Strong**    | **Strong**  |
| Congestion          | **Strong**    | Weak       | Medium        | Medium      |
| Rerouting           | **Strong**    | Medium     | Weak          | Medium      |
| Planned exercise    | Medium        | **Strong** | Weak          | **Strong**  |

This is where your multi-layer architecture becomes useful.

---

# 64. What each layer means conceptually

An easy way to explain it is:

### Traffic layer

> “What are ships doing?”

### Security layer

> “What is happening around the chokepoint?”

### Environmental layer

> “Are physical/environmental conditions deteriorating?”

### Operational layer

> “Are authorities restricting or warning shipping?”

And finally:

### Combined layer

> “Do multiple independent types of evidence point toward stress?”

---

# 65. A medical analogy

If someone has no maritime background, this analogy works well.

Imagine monitoring someone's health.

Traffic is like measuring:

```text
heart rate
blood pressure
temperature
```

You notice something abnormal.

External-risk information is like learning:

```text
the person was exposed to an infection
```

Traffic tells you:

> Symptoms are appearing.

External data tells you:

> There is a reason risk may be increasing even before symptoms appear.

Your project combines both.

---

# 66. Another simple analogy: smoke and fire risk

Traffic anomalies are like:

$$
Smoke.
$$

Security/environment/operational signals are like:

$$
Conditions\ that\ could\ start\ a\ fire.
$$

Your original model detected smoke.

The new model is trying to detect both:

```text
fire-producing conditions
+
smoke
```

That's the conceptual upgrade.

---

# 67. What is already finished

At this point you have:

* eight-chokepoint traffic dataset;
* expected-normal XGBoost model;
* causal residual anomalies;
* Kalman/state-change layer;
* container/tanker/dry-bulk channels;
* causal port/channel thresholds;
* traffic warning hierarchy;
* verified disruption catalogue;
* predictability classes;
* four-region ACLED security dataset;
* geographic distance mapping;
* temporal security decay;
* causal normalized security score;
* daily traffic + security merge;
* four combined warning states;
* a 2020–2026 continuous joined dataset.

That's already a substantial system.

---

# 68. What you are doing right now

Right now you are at:

$$
\boxed{
\text{External-signal validation}
}
$$

Specifically:

> Does ACLED security information warn earlier than traffic for security-driven events?

You are about to calculate:

```text
traffic_detected
traffic_lead_days

security_detected
security_lead_days

compound_detected

additional_security_lead_days
```

by verified event.

---

# 69. What comes immediately after this

Once you have those event results:

### Step 1

Inspect ACLED performance by:

```text
predictability_class
```

### Step 2

Measure continuous ACLED false alerts.

### Step 3

Calibrate the external-security threshold without overfitting event detection.

### Step 4

Test threshold sensitivity.

For example:

$$
0.70,0.75,0.80,0.85,0.90.
$$

But threshold selection should primarily respect normal-period alert burden.

---

# 70. Then add environmental risk

For Panama particularly:

```text
NASA POWER rainfall
30/90-day precipitation anomalies
possibly Gatún Lake data
```

Then test:

$$
EnvironmentalLead
$$

against:

$$
TrafficLead.
$$

---

# 71. Then operational notices

Build a causal dataset such as:

```text
published_at
effective_date
end_date
port
notice_type
severity
```

for:

* canal restrictions;
* navigation notices;
* security advisories;
* closures.

---

# 72. Eventually, a disruption probability model may become possible

Once the verified event catalogue becomes much larger, you could potentially estimate:

$$
P(
Disruption_{t:t+7}=1
|
Traffic,
Security,
Environment,
Operations
).
$$

Initially, an interpretable logistic model might even be better than another XGBoost:

$$
logit(p_t)
=
\beta_0+
\beta_1Traffic+
\beta_2Security+
\beta_3Environment+
\beta_4Operations.
$$

But you're not ready for that yet because the disruption sample is still small.

---

# 73. What your project is NOT

It is not:

> A magical AI that predicts every maritime accident.

It is not:

> A guaranteed disruption probability.

It is not:

> A model that can foresee completely random groundings.

It is not:

> Just another ship-traffic forecast.

---

# 74. What your project IS

It is:

$$
\boxed{
\text{A causal, multi-signal maritime chokepoint early-warning framework}
}
$$

that compares:

* expected vs actual shipping behaviour;
* persistent traffic-state changes;
* fleet-specific anomalies;
* geopolitical/security pressure;
* later environmental conditions;
* later operational restrictions.

And it asks whether these signals provide useful warning before verified disruptions.

---

# 75. Your central contribution

If I had to describe the contribution simply:

> Existing traffic data can show when shipping behaviour starts becoming abnormal. But traffic may only show the consequence of a disruption. This project adds external information about possible causes, allowing us to investigate whether security, environmental, and operational signals can provide earlier warning before traffic visibly changes.

That is the core idea.

---

# 76. 30-second explanation

If someone asks:

> “What is your project?”

You can say:

> I am developing an early-warning system for eight major maritime chokepoints such as Suez, Panama and Hormuz. The first part learns what normal vessel traffic should look like and detects unusual changes in vessel counts, capacity and fleet behaviour. The second part adds external risk information such as geopolitical conflict from ACLED. The goal is to determine whether external risk appears before traffic changes and therefore provides additional warning before a verified disruption.

---

# 77. One-minute explanation

A slightly fuller version:

> The project monitors eight important global shipping chokepoints. I first use historical vessel traffic to train an XGBoost model that estimates expected normal traffic. I compare actual traffic with the forecast and use Kalman filtering and persistence measures to distinguish isolated noise from sustained traffic stress. Separate signals are maintained for total traffic, container ships, tankers and dry-bulk vessels. I then added a geopolitical security layer using ACLED conflict data. Security events are weighted by their severity, their distance from the chokepoint and how recently they occurred. The traffic and security signals remain separate so I can identify cases where external risk rises before ships react. Finally, I validate the warnings against a catalogue of verified disruptions and compare detection rates, lead times and false-alert burden.

---

# 78. Project map

The entire project can be remembered as:

```text
PROBLEM
   ↓
Maritime chokepoint disruptions
   ↓

DATA
   ├── Vessel traffic
   ├── ACLED security
   ├── Environmental [next]
   └── Operational notices [next]
   ↓

NORMAL MODEL
   ↓
XGBoost expected traffic
   ↓

ANOMALY MODEL
   ↓
Residuals + Kalman + persistence
   ↓

TRAFFIC STRESS
   ↓
System / Container / Tanker / Dry bulk
   ↓

SECURITY MODEL
   ↓
ACLED events
   ↓
Severity
   ↓
Distance decay
   ↓
Temporal decay
   ↓
Security risk
   ↓

COMBINED STATES
   ├── Normal
   ├── Traffic anomaly
   ├── External precursor
   └── Compound warning
   ↓

VERIFIED EVENTS
   ↓
Compare warnings with onset dates
   ↓

METRICS
   ├── Detection
   ├── Lead time
   ├── Additional external lead
   └── False alerts
   ↓

QUESTION
   ↓
Does external cause information warn
earlier than traffic symptoms?
```

---

# 79. Where the project stands today

You are roughly here:

```text
Traffic model              ✅
Causal traffic warning     ✅
Fleet-specific channels    ✅
Verified events            ✅
ACLED collection           ✅
8-port security coverage   ✅
Distance weighting         ✅
Temporal decay             ✅
Security normalization     ✅
Traffic + ACLED merge      ✅
Combined states            ✅

Event lead-time test       ← YOU ARE HERE

Security threshold tuning  NEXT
False-alert validation     NEXT
Panama environment layer   NEXT
Operational notices        LATER
Full multi-risk model      LATER
```

That is the cleanest way to think about the entire project.

### Research context

The direction is consistent with maritime-risk research showing that chokepoint disruptions are not solely traffic phenomena: geopolitical conflict, climate shocks, operational restrictions and rerouting interact with vessel behaviour.

*Paladinou, G. (2025). The geopolitical importance of maritime choke points and the Northern Sea Route. University of Piraeus. [Link](https://dione.lib.unipi.gr/xmlui/handle/unipi/18812)*

*Lee, P. (2025). How Far Does a Climate Shock Travel? Effect of the Panama Canal Disruption on US West Coast Maritime Traffic and Air Pollution. [Link](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5163721)*

*Yu, A. (2026). Cascading Failures in the Global Container Shipping Network: Systemic Impacts of Escalating Disruptions in Middle Eastern Maritime Choke-Points. Global Networks. [Link](https://onlinelibrary.wiley.com/doi/abs/10.1111/glob.70058)*

*Véronneau, S., Yoho, K., & Kline, J. (2026). Merchant ship operations in conflict zones: risks and mitigation strategies. Journal of Transportation Security. [Link](https://link.springer.com/article/10.1007/s12198-026-00369-4)*

*Bolat, F., & Demirel, H. (2026). Satellite-Based Atmospheric Gas Monitoring in Maritime Chokepoints: Integration of Sentinel-5P TROPOMI and AIS Data. Gases. [Link](https://www.mdpi.com/2673-5628/6/3/38)*

*Pekkanen, S. M., Aoki, S., & Mittleman, J. (2022). Small satellites, big data: uncovering the invisible in maritime security. International Security, 47(2), 177–216. [Link](https://direct.mit.edu/isec/article-abstract/47/2/177/113547)*

*Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. Computational Statistics & Data Analysis, 120, 70–83. [Link](https://www.sciencedirect.com/science/article/pii/S0167947317302384)*

*Notteboom, T., Haralambides, H., & Cullinane, K. (2024). The Red Sea Crisis: ramifications for vessel operations, shipping networks, and maritime supply chains. Maritime Economics & Logistics. [Link](https://link.springer.com/article/10.1057/s41278-024-00287-z)*

This gives you the full story from **“why are we doing this?”** through **“what does each model do?”** to **“what are we testing now?”**.
