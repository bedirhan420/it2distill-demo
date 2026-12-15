# Rule base: gaussian-nie_tan-r6-o0-bin-cov0.1 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

5. **IF** x velocity is mostly strongly positive **AND** y velocity is mostly strongly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine off, fire left engine [raw -0.65, -0.81]  
   _support 0.27, dominant in 62% of states_
2. **IF** y height is mostly very high **AND** x velocity is mostly strongly negative **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **AND** left leg is in contact **THEN** main engine off, fire right engine [raw -1.01, +2.35]  
   _support 0.21, dominant in 31% of states_
6. **IF** x position is mostly strongly negative **AND** y height is mostly medium **AND** x velocity is mostly strongly negative **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine ON ~100%, fire right engine [raw +3.89, +1.38]  
   _support 0.17, dominant in 7% of states_
1. **IF** y height is mostly high **AND** x velocity is mostly strongly positive **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is not in contact **THEN** main engine off, fire left engine [raw -2.22, -2.93]  
   _support 0.14, dominant in 0% of states_
4. **IF** y height is mostly very low **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is not in contact **THEN** main engine ON ~100%, fire left engine [raw +4.25, -1.14]  
   _support 0.11, dominant in 0% of states_
3. **IF** y height is medium to very high **AND** x velocity is mostly strongly negative **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is positive to strongly positive **THEN** main engine off, fire right engine [raw -4.51, +0.51]  
   _support 0.09, dominant in 0% of states_
