# Rule base: gaussian-nie_tan-r16-o0-cov0.1 (teacher 0, student 0)

The model's decision is a weighted blend of ALL rules; each state is mostly decided by its few most active rules (see support / dominance).

13. **IF** x position is mostly strongly negative **AND** y height is mostly medium **AND** x velocity is mostly strongly negative **AND** y velocity is mostly near zero **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly positive **THEN** fire right engine (p=1.00)  
   _support 0.34, dominant in 26% of states_
5. **IF** x position is mostly strongly positive **AND** y height is mostly very high **AND** x velocity is mostly strongly positive **AND** y velocity is mostly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** right leg is not in contact **THEN** fire left engine (p=1.00)  
   _support 0.31, dominant in 51% of states_
16. **IF** x position is mostly strongly positive **AND** y height is very low to medium **AND** x velocity is mostly strongly positive **AND** tilt angle is mostly strongly negative **AND** angular velocity is mostly strongly negative **AND** left leg is mostly in contact **THEN** fire left engine (p=1.00)  
   _support 0.10, dominant in 9% of states_
7. **IF** x position is mostly strongly positive **AND** y height is mostly very low **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative to negative **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly negative **THEN** fire main engine (p=1.00)  
   _support 0.08, dominant in 0% of states_
6. **IF** y height is high to very high **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative to near zero **AND** tilt angle is strongly positive **AND** angular velocity is mostly strongly negative **THEN** fire main engine (p=1.00)  
   _support 0.04, dominant in 5% of states_
12. **IF** x position is mostly near zero **AND** x velocity is mostly strongly positive **AND** y velocity is strongly negative **AND** tilt angle is mostly strongly positive **AND** angular velocity is mostly strongly negative **THEN** fire main engine (p=1.00)  
   _support 0.04, dominant in 0% of states_
14. **IF** y velocity is strongly negative **THEN** fire main engine (p=0.87)  
   _support 0.03, dominant in 3% of states_
11. **IF** x position is mostly strongly positive **AND** x velocity is mostly strongly positive **AND** tilt angle is mostly negative **AND** angular velocity is mostly strongly negative **AND** left leg is not in contact **AND** right leg is in contact **THEN** fire left engine (p=1.00)  
   _support 0.02, dominant in 4% of states_
10. **IF** x position is mostly strongly negative **AND** y height is high to very high **AND** x velocity is mostly strongly negative **AND** y velocity is positive to strongly positive **AND** angular velocity is mostly strongly positive **THEN** fire right engine (p=0.68)  
   _support 0.02, dominant in 1% of states_
8. **IF** x position is mostly strongly positive **AND** y height is high to very high **AND** x velocity is mostly strongly positive **AND** y velocity is near zero to positive **AND** tilt angle is strongly negative to negative **THEN** fire left engine (p=1.00)  
   _support 0.02, dominant in 0% of states_
4. **IF** y velocity is strongly negative **THEN** fire main engine (p=1.00)  
   _support 0.00, dominant in 0% of states_
9. **IF** y height is very high **AND** y velocity is positive **AND** tilt angle is strongly positive **THEN** fire left engine (p=0.98)  
   _support 0.00, dominant in 0% of states_
2. **IF** *(always applicable)* **THEN** fire main engine (p=0.58)  
   _support 0.00, dominant in 0% of states_
1. **IF** *(always applicable)* **THEN** do nothing (p=0.42)  
   _support 0.00, dominant in 0% of states_
15. **IF** *(always applicable)* **THEN** fire main engine (p=0.44)  
   _support 0.00, dominant in 0% of states_
3. **IF** *(always applicable)* **THEN** do nothing (p=0.43)  
   _support 0.00, dominant in 0% of states_
