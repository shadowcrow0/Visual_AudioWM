# Meeting summary (draft to send to the advisor)

Written 2026-12-29 from a speech-to-text transcript of the meeting; the meeting's own date is to be filled in.
The summary holds only what was said in the meeting. The last section is NOT from the meeting and is marked so.
No names are written here on purpose.

---

**Subject: Summary of our meeting on [date] — please correct anything I got wrong**

Hi [advisor],

Here is my summary of what we discussed and agreed on. Please tell me if anything is missing or wrong.

**1. Proposal: how to report the stimuli and the adaptive procedure**

- I will write a full verbal description of how the stimuli were created and manipulated by computer.
- The proposal's main text gets a very short summary of that process. The detailed description becomes
  supplementary material, available on request, because we do not know how much detail the committee will want.
- Adaptive procedure: the main text says that an adaptive procedure is used; the actual steps go into the
  supplementary material. Committee members who know adaptive methods may ask detailed questions about it.
- The detailed version is also for us: in five years nobody will remember which decisions were made.

**2. GRT design**

- The design we are working from (agreed last week): no cue. After the study phase, one colour + sound item is
  shown at the centre of the screen as the probe, and the participant answers with the LOCATION where that item
  was studied (four response locations = the four study locations).
- Clarified today: because the answer is the studied location itself, the correct response location and the
  studied location are the same. There is no location–response incongruence in this design.
- Issue raised today (not solved): an error can come from three sources — memory for the colour, memory for the
  sound, or memory for the location. A participant can be certain about the item and still not remember where it
  was. So when we see a confusion, we cannot tell whether it is a colour, a sound or a location confusion, and a
  confusion in the GRT sense may be a spatial one.
- The adaptive calibration makes the colours (and the sounds) confusable, but it does not remove location as a
  source of error.
- Neither of us has a solution yet. You will take some time this week to think about it.
- An idea I raised (not decided): probe with a location only and ask which item was there, to separate spatial
  information from the audiovisual integration. You said it could work; the response would stay 2 x 2.

**3. How we work**

- Design is iterative: we fix a concrete design, look for what is wrong with it, and build the next one from
  that. A different position from one week to the next is part of that process and not a reversal of a final
  decision.
- From now on I write a summary at the end of each meeting and send it to you, and we both confirm that this is
  what was agreed.
- I should defend the approach I think is right; your challenges are part of the process and do not mean you
  think I am wrong.

**4. Writing status**

- Methods: the SFT part is mostly written. Nothing is written for GRT yet; GRT was not covered in my literature
  review, and I need to read more before I write it.

**Action items**

- Me: write the detailed description of the stimulus construction and of the adaptive procedures (supplement),
  and the short summary for the main text.
- Me: read more of the GRT literature before writing the GRT method.
- You: think about the location-confusion problem this week.
- Both: confirm this summary.

Best,
[name]

---

## Not from the meeting: points I could bring next time (my own position, to be defended)

These are my notes for the next meeting. They were not discussed. What each can achieve is reasoned from the
design and the program, not shown by data or simulation.

1. **Last week's change traded one problem for another.** With a cue, the probe displays the answer on trials
   with a correct cue, so those trials are identification and not memory. Without a cue the task is real recall,
   and the price is location as a third source of error. Both statements hold; the question is how to pay the
   price.
2. **Location errors and feature errors should look different.** If the location is forgotten, the other three
   corners are about equally likely, so "colour differs", "sound differs" and "both differ" errors come out
   about equal. A colour or sound confusion puts errors on the item that differs in ONE feature, and "both
   differ" is the rarest. The program assigns items to corners and the study order at random on every trial
   (`GRTv3_nocue_EN.py:1219`, `:1222`), so "chose a neighbouring corner" and "chose the item shown just before or
   after" can be tested separately from feature similarity. The data file has the chosen corner, what was in each
   corner and the order.
3. **But guessing is not harmless.** The project's own note (`review/voicing×顏色互動_資料怎麼量到.md`, the part on
   guessing) computed that 5 % uniform guessing produces an apparent colour–sound dependence (log odds ratio of
   about +0.8) when the two dimensions are in truth independent. Forgetting a location acts like guessing, so
   its size has to be estimated, not assumed small.
4. **Calibration is affected too.** In the colour calibration two of the four corners hold the target colour, so
   a forgotten location still gives a correct answer half of the time: the best possible accuracy is about
   1 - (location forgetting rate) / 2. The adaptive model assumes an upper limit of about 0.98
   (`GRTv3_nocue_EN.py:883`, `LAPSE = 0.08`). If more than about 4 % of locations are forgotten, the calibrated
   levels are biased.
5. **Three ways to deal with it, all on top of the existing program:** (a) analysis only, as in point 2;
   (b) anchor trials in which colour and sound are far apart, so that an error can only be a location error, to
   estimate the location forgetting rate; (c) a second kind of probe (location only, report the item), combined
   with the present one. The location-only probe alone has the mirror problem: every answer is an item that was
   studied somewhere, so a wrong item can be a feature error or an item moved from another location.
