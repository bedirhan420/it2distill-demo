# Rule base: gaussian-nie_tan-r12-o0-bin-cb2-cov0.1-sp0.003 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

1. **IF** x position is mostly strongly negative **AND** y height is mostly high **AND** x velocity is mostly strongly negative **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **AND** right leg is not in contact **THEN** main engine ON ~86%, fire right engine [raw +0.71, +1.57]  
   _support 0.31, dominant in 67% of states_
7. **IF** y height is medium to very high **AND** x velocity is mostly strongly positive **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is not in contact **AND** right leg is not in contact **THEN** main engine off, fire left engine [raw -1.48, -1.93]  
   _support 0.18, dominant in 3% of states_
12. **IF** y height is mostly very low **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **AND** left leg is in contact **THEN** main engine ON ~54%, fire right engine [raw +0.07, +1.20]  
   _support 0.17, dominant in 21% of states_
11. **IF** y height is mostly medium **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative to negative **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine ON ~100%, fire left engine [raw +1.83, -1.91]  
   _support 0.12, dominant in 0% of states_
6. **IF** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine ON ~57%, fire left engine [raw +0.13, -1.28]  
   _support 0.11, dominant in 7% of states_
3. **IF** y height is high to very high **AND** x velocity is mostly strongly negative **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine off, fire right engine [raw -1.85, +1.84]  
   _support 0.04, dominant in 1% of states_
10. **IF** y velocity is near zero to strongly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine off, fire left engine [raw -1.28, -1.69]  
   _support 0.04, dominant in 0% of states_
5. **IF** y height is mostly high **AND** x velocity is mostly strongly negative **AND** y velocity is near zero to strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine off, fire right engine [raw -1.82, +1.44]  
   _support 0.02, dominant in 0% of states_
9. **IF** y height is very high **AND** y velocity is near zero to strongly positive **THEN** main engine off, fire right engine [raw -0.49, +0.69]  
   _support 0.01, dominant in 1% of states_
