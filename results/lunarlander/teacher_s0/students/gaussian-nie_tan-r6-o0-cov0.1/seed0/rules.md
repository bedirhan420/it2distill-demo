# Rule base: gaussian-nie_tan-r6-o0-cov0.1 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

5. **IF** x position is mostly strongly negative **AND** y height is mostly medium **AND** x velocity is mostly strongly negative **AND** y velocity is mostly strongly negative **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **AND** right leg is not in contact **THEN** fire right engine (p=1.00)  
   _support 0.32, dominant in 69% of states_
4. **IF** x position is mostly strongly positive **AND** y height is mostly high **AND** x velocity is mostly strongly positive **AND** y velocity is mostly negative **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** right leg is not in contact **THEN** fire left engine (p=1.00)  
   _support 0.25, dominant in 9% of states_
6. **IF** x position is mostly negative **AND** y height is mostly very high **AND** x velocity is mostly strongly negative **AND** y velocity is near zero to strongly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly positive **THEN** fire right engine (p=0.70)  
   _support 0.24, dominant in 12% of states_
2. **IF** x position is mostly near zero **AND** y height is very low to medium **AND** x velocity is mostly strongly positive **AND** y velocity is positive to strongly positive **AND** tilt angle is mostly negative **AND** angular velocity is mostly positive **AND** left leg is mostly in contact **THEN** do nothing (p=1.00)  
   _support 0.09, dominant in 9% of states_
3. **IF** x position is mostly strongly positive **AND** y height is mostly medium **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly negative **THEN** fire main engine (p=1.00)  
   _support 0.07, dominant in 0% of states_
1. **IF** y velocity is strongly negative **THEN** fire main engine (p=0.99)  
   _support 0.01, dominant in 1% of states_
