# Rule base: gaussian-nie_tan-r12-o0-bin-cb2-cov0.1-sp0.01 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

1. **IF** x position is mostly strongly negative **AND** y height is mostly high **AND** x velocity is mostly strongly negative **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **AND** left leg is not in contact **THEN** main engine ON ~67%, fire right engine [raw +0.34, +1.13]  
   _support 0.42, dominant in 68% of states_
12. **IF** y velocity is near zero to strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine off, fire right engine [raw -0.08, +1.08]  
   _support 0.19, dominant in 23% of states_
7. **IF** y height is medium to very high **AND** x velocity is mostly strongly positive **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is not in contact **THEN** main engine off, fire left engine [raw -1.13, -1.99]  
   _support 0.16, dominant in 2% of states_
11. **IF** y height is mostly very low **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative to negative **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is not in contact **THEN** main engine ON ~100%, fire left engine [raw +1.93, -1.97]  
   _support 0.10, dominant in 0% of states_
10. **IF** y velocity is near zero to strongly positive **AND** tilt angle is strongly negative to negative **AND** angular velocity is mostly strongly negative **THEN** main engine off, fire left engine [raw -0.84, -1.96]  
   _support 0.07, dominant in 3% of states_
9. **IF** y height is very high **AND** x velocity is mostly strongly negative **AND** y velocity is mostly strongly positive **THEN** main engine off, fire right engine [raw -1.11, +1.02]  
   _support 0.03, dominant in 2% of states_
6. **IF** angular velocity is strongly negative **THEN** main engine ON ~61%, fire left engine [raw +0.22, -1.09]  
   _support 0.01, dominant in 2% of states_
3. **IF** y height is high to very high **AND** x velocity is strongly negative to negative **AND** y velocity is negative to near zero **THEN** main engine off, fire right engine [raw -1.95, +1.33]  
   _support 0.01, dominant in 0% of states_
5. **IF** x velocity is strongly negative to negative **AND** y velocity is strongly positive **THEN** main engine off, fire right engine [raw -1.98, +0.85]  
   _support 0.01, dominant in 0% of states_
2. **IF** y height is very low **AND** y velocity is near zero **THEN** main engine ON ~100%, fire left engine [raw +1.96, -1.72]  
   _support 0.01, dominant in 0% of states_
