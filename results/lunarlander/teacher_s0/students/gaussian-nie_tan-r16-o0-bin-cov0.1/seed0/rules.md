# Rule base: gaussian-nie_tan-r16-o0-bin-cov0.1 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

15. **IF** x position is mostly strongly positive **AND** y height is mostly very high **AND** x velocity is mostly strongly positive **AND** y velocity is mostly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** fire left engine (p=1.00)  
   _support 0.29, dominant in 65% of states_
8. **IF** x position is mostly strongly positive **AND** y height is mostly very low **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative to negative **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly negative **THEN** fire main engine (p=1.00)  
   _support 0.15, dominant in 7% of states_
2. **IF** x position is mostly strongly negative **AND** x velocity is mostly strongly negative **AND** y velocity is mostly positive **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** fire right engine (p=1.00)  
   _support 0.14, dominant in 1% of states_
13. **IF** x position is mostly strongly negative **AND** y height is mostly medium **AND** x velocity is mostly strongly negative **AND** y velocity is mostly positive **AND** tilt angle is mostly strongly positive **AND** angular velocity is positive to strongly positive **THEN** fire right engine (p=1.00)  
   _support 0.11, dominant in 1% of states_
16. **IF** x position is mostly positive **AND** y height is very low to medium **AND** x velocity is mostly strongly positive **AND** y velocity is mostly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is in contact **THEN** do nothing (p=1.00)  
   _support 0.08, dominant in 11% of states_
14. **IF** x position is mostly strongly negative **AND** x velocity is mostly negative **AND** y velocity is strongly negative **THEN** fire main engine (p=1.00)  
   _support 0.06, dominant in 5% of states_
6. **IF** x position is strongly positive **AND** x velocity is strongly positive **AND** y velocity is strongly negative to near zero **AND** tilt angle is strongly positive **AND** angular velocity is mostly strongly negative **THEN** fire main engine (p=1.00)  
   _support 0.04, dominant in 5% of states_
5. **IF** y height is high to very high **AND** x velocity is mostly negative **AND** tilt angle is strongly negative **AND** angular velocity is mostly strongly negative **THEN** fire left engine (p=1.00)  
   _support 0.03, dominant in 2% of states_
10. **IF** y height is very high **AND** x velocity is strongly positive **AND** y velocity is mostly strongly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **THEN** fire left engine (p=1.00)  
   _support 0.03, dominant in 2% of states_
4. **IF** x position is mostly strongly negative **AND** y height is medium to very high **AND** x velocity is strongly negative **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **AND** right leg is not in contact **THEN** fire right engine (p=1.00)  
   _support 0.03, dominant in 1% of states_
7. **IF** x position is strongly negative to negative **AND** y height is mostly very high **AND** x velocity is strongly negative **AND** y velocity is mostly negative **AND** tilt angle is mostly strongly negative **AND** angular velocity is strongly positive **THEN** fire right engine (p=1.00)  
   _support 0.02, dominant in 0% of states_
11. **IF** x velocity is negative to near zero **AND** left leg is not in contact **THEN** fire left engine (p=0.73)  
   _support 0.01, dominant in 0% of states_
12. **IF** y velocity is strongly negative **THEN** fire main engine (p=1.00)  
   _support 0.01, dominant in 0% of states_
9. **IF** x velocity is mostly strongly negative **AND** tilt angle is strongly positive **AND** angular velocity is strongly positive **THEN** fire right engine (p=1.00)  
   _support 0.01, dominant in 0% of states_
