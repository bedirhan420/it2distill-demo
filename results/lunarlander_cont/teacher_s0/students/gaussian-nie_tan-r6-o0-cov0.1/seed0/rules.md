# Rule base: gaussian-nie_tan-r6-o0-cov0.1 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

6. **IF** x position is mostly strongly negative **AND** x velocity is mostly strongly negative **AND** y velocity is mostly strongly negative **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine ON ~100%, fire right engine [raw +1.39, +1.36]  
   _support 0.37, dominant in 64% of states_
5. **IF** x velocity is mostly strongly positive **AND** y velocity is mostly strongly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is mostly not in contact **THEN** main engine off, fire left engine [raw -0.22, -1.79]  
   _support 0.24, dominant in 18% of states_
4. **IF** x velocity is mostly strongly positive **AND** y velocity is strongly negative to near zero **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** main engine ON ~100%, fire left engine [raw +1.31, -1.34]  
   _support 0.15, dominant in 15% of states_
2. **IF** y height is mostly high **AND** x velocity is mostly strongly negative **AND** y velocity is near zero to strongly positive **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **AND** left leg is mostly in contact **AND** right leg is mostly not in contact **THEN** main engine off, fire right engine [raw -3.54, +1.13]  
   _support 0.09, dominant in 0% of states_
1. **IF** x position is mostly strongly positive **AND** y height is very high **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly negative **THEN** main engine off, fire left engine [raw -2.81, -1.45]  
   _support 0.07, dominant in 2% of states_
3. **IF** y height is very high **AND** x velocity is mostly strongly negative **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** main engine off, fire right engine [raw -1.64, +2.72]  
   _support 0.07, dominant in 1% of states_
